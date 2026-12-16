from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import unquote, urlsplit

import collada
import numpy as np
import scipy
import trimesh
from scipy.spatial.transform import Rotation

from demo2eval.adapters.robots.description import (
    COLLISION_TAG,
    EXCLUSION_TAG,
    normalize_urdf_extensions,
)
from demo2eval.adapters.robots.model import GeometryModel, numbers
from demo2eval.domain.embodiment import FingerTransmission


def _vec(text: str | None, default: tuple, label: str) -> np.ndarray:
    try:
        result = np.asarray(default if text is None else text.split(), dtype=float)
    except ValueError as exc:
        raise ValueError(f"{label}: expected numeric vector") from exc
    if result.shape != (len(default),) or not np.isfinite(result).all():
        raise ValueError(f"{label}: expected {len(default)} finite values")
    return result


def _pose(parent: ET.Element) -> dict[str, str]:
    origins = parent.findall("origin")
    if len(origins) > 1:
        raise ValueError("multiple origins are unsupported")
    node = origins[0] if origins else ET.Element("origin")
    xyz = _vec(node.get("xyz"), (0, 0, 0), "origin xyz")
    rpy = _vec(node.get("rpy"), (0, 0, 0), "origin rpy")
    q = Rotation.from_euler("xyz", rpy).as_quat()
    return {"pos": numbers(xyz), "quat": numbers(q[[3, 0, 1, 2]])}


def _hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class URDFModel:
    """Build the hierarchy consumed by GLB export and geometric calibration.

    finger_coordinates maps joints to explicit SI FingerTransmission descriptors;
    legacy (closed_m, open_m) tuples remain slide-only. Mimic coordinates may be
    supplied as checks; include their independent
    driver explicitly, even a virtual slide. state_map requires complete independent
    joint coverage; fk({}) deliberately means zero independent coordinates, without
    clamping source limits (useful for geometric diagnostics).
    """

    family: str | None
    bodies: tuple[ET.Element, ...]
    meshes: dict[str, Path]

    def __init__(
        self,
        source: Path,
        *,
        cache_dir: Path,
        family: str,
        finger_coordinates: Mapping[str, tuple[float, float] | FingerTransmission],
        package_roots: Mapping[str, Path] | None = None,
    ):
        source, cache_dir = Path(source), Path(cache_dir)
        if not source.is_absolute() or not cache_dir.is_absolute():
            raise ValueError("source and owned cache_dir must be absolute paths")
        if not isinstance(family, str) or not family.strip():
            raise ValueError("caller must supply a nonempty family")
        self.source = source.resolve(strict=True)
        self.cache_dir = cache_dir.resolve()
        self.package_roots = {k: Path(v) for k, v in (package_roots or {}).items()}
        if any(not p.is_absolute() for p in self.package_roots.values()):
            raise ValueError("package roots must be explicit absolute paths")
        self.source_hashes: dict[str, str] = {}
        self._record(self.source)
        root = ET.parse(self.source).getroot()
        normalize_urdf_extensions(root)
        allowed = {"link", "joint", "material", COLLISION_TAG, EXCLUSION_TAG}
        if root.tag != "robot" or any(n.tag not in allowed for n in root):
            raise ValueError("expected plain URDF robot with links, joints and materials only")
        links = self._named(root.findall("link"), "link")
        joint_nodes = self._named(root.findall("joint"), "joint")
        if not links:
            raise ValueError("URDF has no links")
        exclusions = []
        for node in root.findall(EXCLUSION_TAG):
            if set(node.attrib) != {"body1", "body2"}:
                raise ValueError("contact exclusion needs exactly two declared body identities")
            a, b = node.get("body1"), node.get("body2")
            if a not in links or b not in links or a == b:
                raise ValueError("contact exclusion references absent or identical bodies")
            exclusions.append((a, b))
        for node in root.findall(COLLISION_TAG):
            if not set(node.attrib) <= {"body", "approximation", "sdf_resolution"}:
                raise ValueError("unknown native collision-cooking option")
            if node.get("body") not in links or node.get("approximation") not in {
                "sdf",
                "convex_decomposition",
            }:
                raise ValueError("native collision cooking needs a known body and approximation")
            if node.get("approximation") == "sdf" and int(node.get("sdf_resolution", "0")) <= 0:
                raise ValueError("SDF cooking needs an explicit positive resolution")
        self.limits: dict[str, tuple[float, float]] = {}
        self.mimics: dict[str, tuple[str, float, float]] = {}
        bodies = {name: ET.Element("body", name=name) for name in links}
        children: set[str] = set()
        for name, joint in joint_nodes.items():
            kind = joint.get("type")
            if kind not in {"fixed", "revolute", "prismatic"}:
                raise ValueError(f"{name}: unsupported joint type {kind!r}")
            if any(
                n.tag not in {"origin", "parent", "child", "axis", "limit", "mimic"} for n in joint
            ):
                raise ValueError(f"{name}: unsupported joint structure")
            for tag in ("parent", "child"):
                if len(joint.findall(tag)) != 1:
                    raise ValueError(f"{name}: needs exactly one {tag}")
            parent, child = (joint.find(tag).get("link") for tag in ("parent", "child"))
            if parent not in links or child not in links or parent == child or child in children:
                raise ValueError(f"{name}: absent link, self edge or multiple parents")
            children.add(child)
            body = bodies[child]
            body.attrib.update(_pose(joint))
            bodies[parent].append(body)
            if kind == "fixed":
                if joint.find("mimic") is not None:
                    raise ValueError(f"{name}: fixed mimic unsupported")
                continue
            if any(len(joint.findall(tag)) > 1 for tag in ("axis", "limit", "mimic")):
                raise ValueError(f"{name}: repeated joint fields")
            axis = joint.find("axis")
            axis = _vec(None if axis is None else axis.get("xyz"), (1, 0, 0), f"{name} axis")
            if np.linalg.norm(axis) == 0:
                raise ValueError(f"{name}: zero axis")
            limit = joint.find("limit")
            if limit is None or not {"lower", "upper"} <= limit.attrib.keys():
                raise ValueError(f"{name}: explicit lower/upper limits required")
            bounds = _vec(f"{limit.get('lower')} {limit.get('upper')}", (0, 0), f"{name} limits")
            if bounds[0] > bounds[1]:
                raise ValueError(f"{name}: reversed limits")
            self.limits[name] = tuple(bounds)
            ET.SubElement(
                body,
                "joint",
                name=name,
                type="slide" if kind == "prismatic" else "hinge",
                axis=numbers(axis / np.linalg.norm(axis)),
                range=numbers(bounds),
            )
            mimic = joint.find("mimic")
            if mimic is not None:
                coeff = _vec(
                    f"{mimic.get('multiplier', '1')} {mimic.get('offset', '0')}",
                    (1, 0),
                    f"{name} mimic",
                )
                self.mimics[name] = (mimic.get("joint"), *coeff)
        roots = set(links) - children
        if len(roots) != 1:
            raise ValueError("URDF must be one rooted link tree")
        body = bodies[roots.pop()]
        seen: set[str] = set()

        def visit(node):
            if node.get("name") in seen:
                raise ValueError("cyclic link hierarchy")
            seen.add(node.get("name"))
            for child in node.findall("body"):
                visit(child)

        visit(body)
        if seen != set(links):
            raise ValueError("disconnected or cyclic link hierarchy")
        # Validate mimic references/cycles before any geometry conversion.
        active = set(self.limits)
        if any(driver not in active for driver, _, _ in self.mimics.values()):
            raise ValueError("mimic driver must be an existing movable joint")
        for name, (driver, _, _) in self.mimics.items():
            if joint_nodes[name].get("type") != joint_nodes[driver].get("type"):
                raise ValueError(f"{name}: mixed-unit mimic unsupported")
        self._active = active
        self._resolve({})
        self.finger_coordinates = {}
        self._finger_transmissions = {}
        for name, endpoints in finger_coordinates.items():
            if name not in active:
                raise ValueError(f"{name}: finger coordinates require an existing movable joint")
            kind = joint_nodes[name].get("type")
            if isinstance(endpoints, FingerTransmission):
                # Revalidate descriptors even if constructed without Pydantic validation.
                finger = FingerTransmission.model_validate(endpoints.model_dump())
                if finger.joint != name:
                    raise ValueError(f"{name}: transmission joint identity differs")
            elif kind != "prismatic":
                raise ValueError(f"{name}: finger coordinates require an existing prismatic joint")
            else:
                coords = np.asarray(endpoints, dtype=float)
                if coords.shape != (2,) or not np.isfinite(coords).all() or coords[0] == coords[1]:
                    raise ValueError(f"{name}: need distinct finite closed/open metre coordinates")
                finger = FingerTransmission(joint=name, closed=coords[0], open=coords[1])
            if finger.unit != ("m" if kind == "prismatic" else "rad"):
                raise ValueError(f"{name}: transmission SI unit differs from source joint type")
            coords = np.asarray([finger.closed, finger.open, *(q for _, q in finger.curve)])
            low, high = self.limits[name]
            if np.any(coords < low) or np.any(coords > high):
                raise ValueError(f"{name}: finger coordinates outside source limits")
            self.finger_coordinates[name] = (finger.closed, finger.open)
            self._finger_transmissions[name] = finger
        for name in self.finger_coordinates:
            driver = name
            while driver in self.mimics:
                driver = self.mimics[driver][0]
            if driver not in self.finger_coordinates:
                raise ValueError(f"{name}: explicitly map independent mimic driver {driver}")
        affected = set(self.finger_coordinates)
        for name in self.mimics:
            driver = name
            while driver in self.mimics:
                driver = self.mimics[driver][0]
            if driver in self.finger_coordinates:
                affected.add(name)
        # Piecewise-linear transmissions and affine mimics need checking at every knot.
        openings = {0.0, 1.0} | {
            x for finger in self._finger_transmissions.values() for x, _ in finger.curve
        }
        for opening in sorted(openings):
            resolved = self._resolve(
                {
                    n: finger.target(opening, 0)[0]
                    for n, finger in self._finger_transmissions.items()
                }
            )
            for name in affected:
                low, high = self.limits[name]
                if not low - 1e-10 <= resolved[name] <= high + 1e-10:
                    raise ValueError(f"{name}: transmitted finger travel outside source limits")
        materials = self._named(root.findall("material"), "material")
        meshes = {}
        self.collision_geoms = {name: [] for name in links}
        for name, link in links.items():
            if any(n.tag not in {"inertial", "visual", "collision"} for n in link):
                raise ValueError(f"{name}: unsupported link structure")
            for kind in ("visual", "collision"):
                for shape in link.findall(kind):
                    geometry = shape.findall("geometry")
                    if len(geometry) != 1 or len(geometry[0]) != 1 or geometry[0][0].tag != "mesh":
                        raise ValueError(f"{name}: only single mesh geometry is supported")
                    mesh = geometry[0][0]
                    path = self._resource(mesh.get("filename", ""), self.source)
                    scale = _vec(mesh.get("scale"), (1, 1, 1), f"{name} mesh scale")
                    if np.any(scale <= 0):
                        raise ValueError(
                            f"{name}: mesh scale must be positive (reflection unsupported)"
                        )
                    cached = self._convert(path, scale)
                    key = cached.stem
                    meshes[key] = cached
                    pose = _pose(shape)
                    if kind == "collision":
                        self.collision_geoms[name].append(ET.Element("geom", mesh=key, **pose))
                    else:
                        geom = ET.SubElement(bodies[name], "geom", mesh=key, contype="0", **pose)
                        material = shape.find("material")
                        if material is not None:
                            color = material.find("color")
                            if color is None and material.get("name") in materials:
                                color = materials[material.get("name")].find("color")
                            if color is not None:
                                if color.get("rgba") is None:
                                    raise ValueError(f"{name}: source color requires rgba")
                                geom.set("rgba", color.attrib["rgba"])
        # A single actuator may move several mimic links and fixed fingertip pads.
        moved = {
            node.attrib["name"]
            for joint in affected
            for node in bodies[joint_nodes[joint].find("child").attrib["link"]].iter("body")
        }
        self.finger_links = tuple(n for n in links if n in moved and self.collision_geoms[n])
        self._model = GeometryModel(
            body,
            meshes,
            {},
            exclusions=tuple(exclusions),
            family=family,
            source_files=tuple(Path(p) for p in self.source_hashes),
        )
        for attr in (
            "body",
            "bodies",
            "meshes",
            "joints",
            "joint_names",
            "sites",
            "family",
            "source_files",
            "exclusions",
        ):
            setattr(self, attr, getattr(self._model, attr))

    @staticmethod
    def _named(nodes, kind):
        result = {}
        for node in nodes:
            name = node.get("name")
            if not name or name in result:
                raise ValueError(f"empty or duplicate {kind} name: {name!r}")
            result[name] = node
        return result

    @property
    def input_files(self) -> tuple[Path, ...]:
        return self._model.input_files

    def visual_color(self, body: ET.Element, geom: ET.Element) -> tuple[float, ...]:
        return self._model.visual_color(body, geom)

    def _record(self, path: Path) -> Path:
        path = path.resolve(strict=True)
        if not path.is_file():
            raise ValueError(f"resource is not a file: {path}")
        digest = _hash(path)
        if str(path) in self.source_hashes and self.source_hashes[str(path)] != digest:
            raise ValueError(f"source changed during loading: {path}")
        self.source_hashes[str(path)] = digest
        return path

    def _resource(self, uri: str, declared_by: Path) -> Path:
        parsed = urlsplit(uri)
        if not uri or parsed.query or parsed.fragment:
            raise ValueError(f"invalid mesh/resource URI {uri!r} in {declared_by}")
        if parsed.scheme == "package":
            if parsed.netloc not in self.package_roots:
                raise ValueError(f"package {parsed.netloc!r} needs an explicit package_roots entry")
            root = self.package_roots[parsed.netloc].resolve(strict=True)
            path = (root / unquote(parsed.path).lstrip("/")).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f"package URI escapes its declared root: {uri}")
        elif parsed.scheme in {"", "file"} and parsed.netloc in {"", "localhost"}:
            path = Path(unquote(parsed.path))
            if parsed.scheme == "file" and not path.is_absolute():
                raise ValueError(f"file URI must be absolute: {uri}")
            path = path if path.is_absolute() else declared_by.parent / path
        else:
            raise ValueError(f"unsupported resource URI: {uri!r}")
        try:
            return self._record(path)
        except FileNotFoundError as exc:
            raise ValueError(
                f"missing resource {uri!r}, declared by {declared_by}: {path}"
            ) from exc

    def _convert(self, path: Path, scale: np.ndarray) -> Path:
        unit = 1.0
        suffix = path.suffix.lower()
        if suffix == ".dae":
            xml = ET.parse(path).getroot()
            ns = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
            for tag in ("library_controllers", "library_animations"):
                if any(len(n) for n in xml.findall(f"c:{tag}", ns)):
                    raise ValueError(f"{path}: animated/skinned DAE unsupported")
            for node in xml.iter():
                if any(
                    key in {"url", "source"} and not value.startswith("#")
                    for key, value in node.attrib.items()
                ):
                    raise ValueError(f"{path}: external DAE references unsupported")
            for image in xml.findall("c:library_images/c:image/c:init_from", ns):
                self._resource((image.text or "").strip(), path)
            meter = xml.find("c:asset/c:unit", ns)
            if meter is None or meter.get("meter") is None:
                raise ValueError(f"{path}: explicit Collada metre unit required")
            unit = float(meter.get("meter"))
            up = xml.find("c:asset/c:up_axis", ns)
            if (
                not np.isfinite(unit)
                or unit <= 0
                or up is None
                or (up.text or "").strip() != "Z_UP"
            ):
                raise ValueError(f"{path}: positive Collada unit and explicit Z_UP required")
        elif suffix == ".glb":
            raw = path.read_bytes()
            if len(raw) < 20 or struct.unpack_from("<III", raw) != (0x46546C67, 2, len(raw)):
                raise ValueError(f"{path}: expected GLB 2 container")
            length, kind = struct.unpack_from("<II", raw, 12)
            if kind != 0x4E4F534A:
                raise ValueError(f"{path}: missing GLB JSON chunk")
            doc = json.loads(raw[20 : 20 + length])
            if doc.get("skins") or doc.get("animations") or doc.get("extensionsRequired"):
                raise ValueError(f"{path}: GLB skins/animations/required extensions unsupported")
            if any("uri" in n for n in (*doc.get("buffers", []), *doc.get("images", []))):
                raise ValueError(f"{path}: GLB must embed all buffers/images")
            if any(
                p.get("mode", 4) != 4 or p.get("targets")
                for m in doc.get("meshes", [])
                for p in m.get("primitives", [])
            ):
                raise ValueError(f"{path}: only static GLB triangles supported")
        elif suffix != ".stl":
            raise ValueError(f"{path}: unsupported mesh format {suffix}")
        metadata = {
            "converter_sha256": _hash(Path(__file__)),
            "trimesh": trimesh.__version__,
            "pycollada": collada.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "source": str(path),
            "scale": scale.tolist(),
            "collada_declared_unit_m": unit if suffix == ".dae" else None,
            "collada_surface_policy": "ignore line sets; require supported nonempty surfaces"
            if suffix == ".dae"
            else None,
        }
        dependencies = {str(path): self.source_hashes[str(path)]}
        if suffix == ".dae":
            for image in xml.findall("c:library_images/c:image/c:init_from", ns):
                resource = self._resource((image.text or "").strip(), path)
                dependencies[str(resource)] = self.source_hashes[str(resource)]
        metadata["dependencies"] = dependencies
        key = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        target = self.cache_dir / f"{key}.stl"
        manifest = target.with_suffix(".json")
        if target.is_symlink() or manifest.is_symlink():
            raise ValueError("owned cache entries cannot be symlinks")
        if target.exists() and manifest.exists():
            try:
                saved = json.loads(manifest.read_text())
            except json.JSONDecodeError:
                saved = {}
            if saved.get("conversion") == metadata and saved.get("stl_sha256") == _hash(target):
                return target
        ignored_lines = 0
        if suffix == ".dae":
            dae = collada.Collada(str(path))
            if dae.scene is None:
                raise ValueError(f"{path}: Collada needs an active scene")
            parts = []
            for geometry in dae.scene.objects("geometry"):
                for primitive in geometry.primitives():
                    if isinstance(primitive, collada.lineset.BoundLineSet):
                        ignored_lines += 1
                        continue  # Decorative edges do not contribute surface triangles.
                    if isinstance(primitive, collada.polylist.BoundPolylist):
                        primitive = primitive.triangleset()
                    if not isinstance(primitive, collada.triangleset.BoundTriangleSet):
                        raise ValueError(
                            f"{path}: unsupported Collada primitive {type(primitive).__name__}"
                        )
                    faces = primitive.vertex_index
                    if np.linalg.det(geometry.matrix[:3, :3]) < 0:
                        faces = faces[:, ::-1]
                    parts.append(
                        trimesh.Trimesh(vertices=primitive.vertex, faces=faces, process=False)
                    )
            if not parts or not any(len(part.faces) for part in parts):
                raise ValueError(f"{path}: no supported nonempty Collada surfaces")
            mesh = trimesh.util.concatenate(parts)
            mesh.vertices *= unit
        else:
            if hasattr(trimesh, "load_scene"):
                mesh = trimesh.load_scene(path, process=False, allow_remote=False).to_mesh()
            else:
                scene = trimesh.load(path, force="scene", process=False, allow_remote=False)
                mesh = scene.dump(concatenate=True)
        mesh.vertices *= scale
        if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
            raise ValueError(f"{path}: empty or nonfinite mesh")
        data = mesh.export(file_type="stl")
        self._atomic(target, data)
        self._atomic(
            manifest,
            json.dumps(
                {
                    "conversion": metadata,
                    "stl_sha256": _hash(target),
                    "ignored_collada_line_sets": ignored_lines,
                },
                sort_keys=True,
                indent=2,
            ).encode(),
        )
        return target

    @staticmethod
    def _atomic(path: Path, data: bytes):
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(data)
                stream.flush()
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)

    def _resolve(self, values: Mapping[str, float]) -> dict[str, float]:
        if not set(values) <= self._active:
            raise ValueError(f"unknown joint coordinates: {set(values) - self._active}")
        resolved, visiting = {}, set()

        def value(name):
            if name in visiting:
                raise ValueError(f"cyclic mimic at {name}")
            if name not in resolved:
                visiting.add(name)
                if name in self.mimics:
                    driver, multiplier, offset = self.mimics[name]
                    q = multiplier * value(driver) + offset
                    if name in values and not np.isclose(values[name], q, atol=1e-10, rtol=0):
                        raise ValueError(f"{name}: coordinate conflicts with source mimic")
                else:
                    q = values.get(name, 0.0)
                if np.ndim(q) != 0 or not np.isfinite(q):
                    raise ValueError(f"{name}: coordinate must be a finite scalar")
                resolved[name] = float(q)
                visiting.remove(name)
            return resolved[name]

        for name in sorted(self._active):
            value(name)
        return resolved

    def fk(self, joints: Mapping[str, float]):
        return self._model.fk(self._resolve(joints))

    def state_map(
        self, names: tuple[str, ...], arm: np.ndarray, gripper: float
    ) -> dict[str, float]:
        arm = np.asarray(arm, dtype=float)
        if (
            len(set(names)) != len(names)
            or arm.shape != (len(names),)
            or not np.isfinite(arm).all()
            or np.ndim(gripper) != 0
            or not np.isfinite(gripper)
            or not 0 <= gripper <= 1
        ):
            raise ValueError(
                "state_map needs unique names, finite arm vector and opening in [0, 1]"
            )
        if set(names) & (set(self.finger_coordinates) | set(self.mimics)):
            raise ValueError("arm names overlap finger or mimic mapping")
        values = dict(zip(names, arm, strict=True))
        values.update(
            {
                name: finger.target(gripper, 0)[0]
                for name, finger in self._finger_transmissions.items()
            }
        )
        missing = self._active - set(self.mimics) - set(values)
        if missing:
            raise ValueError(f"state_map missing independent coordinates: {sorted(missing)}")
        return self._resolve(values)
