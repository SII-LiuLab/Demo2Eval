"""World Labs Atlas posed RGBD intake, upload and restartable operation receipt."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import re
import stat
import time
from functools import partial
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from demo2eval.domain.contracts import SceneSpec, read_contract
from demo2eval.rendering.gaussian.registration import Sim3
from demo2eval.runtime.provenance import digest

API = "https://api.atlas.worldlabs.ai/api/v2"
GRIDS = {(1280, 720), (720, 1280), (960, 720), (528, 704)}
ID = re.compile(r"[A-Za-z0-9_-]{1,160}")
POST = "/tasks:posedImages2Splats"
POSE_POST = "/tasks:images2PosedRGBD"
KEY_FILE = Path.home() / ".config" / "worldlabs" / "demo2eval-atlas.key"
PACKET_VERSIONS = {
    f"{namespace}-atlas-background-{version}"
    for namespace in ("demo2eval", "arise")
    for version in (2, 3, 4)
}
PLAN_VERSION = "demo2eval-atlas-operation-1"
POSE_VERSION = "demo2eval-atlas-pose-1"


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def save(path: Path, data: dict):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def checked(record: dict) -> Path:
    path = Path(record["file"])
    if not path.is_absolute() or not path.is_file() or digest(path) != record["sha256"]:
        raise ValueError(f"Atlas input bytes differ from their receipt: {path}")
    return path


def _depth(path: Path) -> np.ndarray:
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    import cv2

    data = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if data is None or data.dtype != np.float32 or data.ndim != 2 or np.isinf(data).any():
        raise ValueError(f"expected a one-channel float EXR with positive metres or NaN: {path}")
    return data


def _camera(row: dict, grid: tuple[int, int], to_atlas: np.ndarray):
    camera = row["camera"]
    k, e = camera["intrinsics"], camera["extrinsics"]
    intrinsics = np.array([k[x] for x in ("fx", "fy", "cx", "cy")])
    position, q = np.array(e["position"]), np.array(e["quaternion"])
    recorded = np.array(row["camera_to_panda_cv"])
    if (
        (k["width"], k["height"]) != grid
        or not np.isfinite(intrinsics).all()
        or min(intrinsics[:2]) <= 0
        or e["coordinateSystem"] != "rdf"
        or position.shape != (3,)
        or q.shape != (4,)
        or not np.isfinite(position).all()
        or not np.isclose(np.linalg.norm(q), 1, atol=1e-6)
        or recorded.shape != (4, 4)
        or not np.allclose(recorded[3], (0, 0, 0, 1))
        or not np.allclose(to_atlas @ recorded[:3, 3], position, atol=1e-6, rtol=0)
        or not np.allclose(
            to_atlas @ recorded[:3, :3], Rotation.from_quat(q).as_matrix(), atol=1e-6, rtol=0
        )
    ):
        raise ValueError(f"camera grid, axes or metric pose changed: {row['key']}")


def prepare(packet_path: Path, plan_path: Path, *, refine: bool = False) -> dict:
    return freeze(plan_path, packet_plan(packet_path, refine=refine))


def build_packet(scene_path: Path, views_path: Path, output: Path) -> dict:
    """Assemble one provider packet from registered, reviewed local images and depth."""
    spec = load(views_path)
    scene_path = scene_path.resolve(strict=True)
    scene = read_contract(scene_path, SceneSpec)
    if spec["episode"] != scene.case or spec["world_frame"] != scene.world_frame:
        raise ValueError("Atlas views must identify the scene episode and metric frame")
    to_atlas = Sim3(1, np.asarray(spec["world_to_atlas_rotation"]), np.zeros(3)).rotation
    grid = tuple(spec["grid_wh"])
    if grid not in GRIDS:
        raise ValueError(f"unsupported Atlas camera grid: {grid}")

    def record(value):
        path = (views_path.parent / value).resolve(strict=True)
        return {"file": str(path), "sha256": digest(path)}

    observations, uploads, frames = [], [], []
    for view in spec["views"]:
        key = _id(view["key"], "view key")
        matrix = np.asarray(view["camera_to_world_cv"], dtype=float)
        if matrix.shape != (4, 4):
            raise ValueError(f"{key}: expected 4x4 camera-to-world in metres")
        Sim3(1, matrix[:3, :3], matrix[:3, 3])
        if view["role"] not in {"exterior", "check"}:
            raise ValueError(f"{key}: role must be exterior or check")
        fx, fy, cx, cy = view["intrinsics"]
        camera = {
            "extrinsics": {
                "position": (to_atlas @ matrix[:3, 3]).tolist(),
                "quaternion": Rotation.from_matrix(to_atlas @ matrix[:3, :3]).as_quat().tolist(),
                "coordinateSystem": "rdf",
            },
            "intrinsics": dict(
                zip(
                    ("fx", "fy", "cx", "cy", "width", "height"),
                    (fx, fy, cx, cy, *grid),
                    strict=True,
                )
            ),
        }
        images = {role: record(view[role]) for role in ("observed", "completion", "keep")}
        depth = record(view["depth"])
        observations.append(
            {
                "key": key,
                "role": view["role"],
                "source_observation": view["source_observation"],
                "camera_to_panda_cv": matrix.tolist(),
                "camera": camera,
                "use_known_pose": True,
                "images": images,
                "depth": depth,
            }
        )
        rgb_slot, depth_slot = f":{key}:rgb", f":{key}:depth"
        uploads.extend(({"slot": rgb_slot, **images["completion"]}, {"slot": depth_slot, **depth}))
        frames.append(
            {
                "imageAsset": {"assetId": rgb_slot},
                "camera": camera,
                "depth": {"depthAsset": {"assetId": depth_slot}},
            }
        )
    packet = {
        "version": "demo2eval-atlas-background-4",
        "case": scene.task.name,
        "episode": scene.case,
        "world": "Atlas Y-up, metres",
        "selected_scene": str(scene_path),
        "selected_scene_sha256": digest(scene_path),
        "panda_to_atlas": to_atlas.tolist(),
        "grid_wh": list(grid),
        "observations": observations,
        "upload_assets": uploads,
        "request_templates": {
            "images2PosedRGBD": {"frames": [{"imageAsset": f["imageAsset"]} for f in frames]},
            "posedImages2Splats": {"posedFrames": frames, "refine": False},
            "posedImages2SplatsRefined": {"posedFrames": frames, "refine": True},
        },
    }
    return freeze(output, packet)


def prepare_from_draft(draft_path: Path, staged: Path, output: Path) -> dict:
    """Keep the exact audited draft inputs for a single refined reconstruction."""
    draft_path, staged = draft_path.resolve(), staged.resolve()
    draft = load(draft_path)
    state_path = draft_path.with_name(draft_path.stem + ".state.json")
    state = load(state_path)
    receipt_path = staged / "import.json"
    receipt = load(receipt_path)
    report_path = staged / "camera-audit/report.json"
    report = load(report_path)
    if (
        draft["request"]["refine"] is not False
        or state["plan_sha256"] != digest(draft_path)
        or state.get("failed")
        or not state.get("result")
        or receipt["result"] != state["result"]
        or receipt["operation_id"] != state["operation_id"]
        or receipt["plan_sha256"] != digest(draft_path)
        or report["plan_sha256"] != digest(draft_path)
        or report["import_sha256"] != digest(receipt_path)
    ):
        raise ValueError("refinement needs a completed draft with an audit of that exact result")
    checked(state["result"])
    checked({"file": str(staged / "atlas-field.npz"), "sha256": receipt["field_sha256"]})
    checked({"file": str(staged / "scene.yaml"), "sha256": receipt["scene_sha256"]})
    checked({"file": str(staged / "raster.yaml"), "sha256": receipt["raster_sha256"]})
    identities = [(view["key"], view["role"]) for view in draft["views"]]
    if [(row["key"], row["role"]) for row in report["views"]] != identities:
        raise ValueError("draft audit view identities do not match the prepared request")
    refined = packet_plan(checked(draft["packet"]), refine=True)
    if (
        refined["assets"] != draft["assets"]
        or refined["views"] != draft["views"]
        or refined["request"] != draft["request"] | {"refine": True}
    ):
        raise ValueError("refined request does not preserve the audited ordered RGBD pairs")
    for slot, record in refined["assets"].items():
        previous = state["assets"][slot]
        if not previous["ready"] or record["sha256"] != previous["sha256"]:
            raise ValueError("draft asset receipt does not match the frozen source bytes")
    refined["admitted_draft"] = {
        "plan": {"file": str(draft_path), "sha256": digest(draft_path)},
        "state": {"file": str(state_path), "sha256": digest(state_path)},
        "audit": {"file": str(report_path), "sha256": digest(report_path)},
        "import": {"file": str(receipt_path), "sha256": digest(receipt_path)},
    }
    return freeze(output, refined)


def packet_plan(packet_path: Path, *, refine: bool = False) -> dict:
    packet_path = packet_path.resolve()
    packet = load(packet_path)
    if packet.get("version") not in PACKET_VERSIONS:
        raise ValueError("expected a demo2eval offline Atlas packet")
    scene_path = checked(
        {"file": packet["selected_scene"], "sha256": packet["selected_scene_sha256"]}
    )
    scene = read_contract(scene_path, SceneSpec)
    if scene.case != packet["episode"] or packet["world"] != "Atlas Y-up, metres":
        raise ValueError("packet does not identify its metric scene")
    to_atlas = Sim3(1, np.array(packet["panda_to_atlas"]), np.zeros(3)).rotation
    grid = tuple(packet["grid_wh"])
    if grid not in GRIDS:
        raise ValueError(f"unsupported Atlas camera grid: {grid}")
    mode = "posedImages2SplatsRefined" if refine else "posedImages2Splats"
    request = packet["request_templates"][mode]
    frames = request["posedFrames"]
    if request.get("refine") is not refine or not 2 <= len(frames) <= (512 if refine else 32):
        raise ValueError("unexpected Atlas refinement mode or frame count")
    rows = {row["key"]: row for row in packet["observations"]}
    declared = {asset["slot"]: asset for asset in packet["upload_assets"]}
    assets, views, fixed_centers = {}, [], []
    for frame in frames:
        if set(frame) != {"imageAsset", "camera", "depth"}:
            raise ValueError(
                "posed Atlas drafts require a camera, RGB asset and linear-depth asset"
            )
        rgb_slot = frame["imageAsset"]["assetId"]
        _, key, role = rgb_slot.split(":")
        row = rows[key]
        depth_slot = frame["depth"]["depthAsset"]["assetId"]
        if (
            role != "rgb"
            or rgb_slot != f":{key}:rgb"
            or depth_slot != f":{key}:depth"
            or rgb_slot in assets
            or frame["camera"] != row["camera"]
            or not row["use_known_pose"]
            or (packet.get("only_reviewed_imagegen_rgb") and not row.get("imagegen"))
        ):
            raise ValueError(f"incorrect or duplicate posed frame: {key}")
        _camera(row, grid, to_atlas)
        for slot, resource, mime in (
            (rgb_slot, row["images"]["completion"], "image/png"),
            (depth_slot, row["depth"], "image/x-exr"),
        ):
            if any(declared[slot][field] != resource[field] for field in ("file", "sha256")):
                raise ValueError(f"upload receipt does not describe {slot}")
            path = checked(resource)
            assets[slot] = {
                "file": str(path),
                "sha256": resource["sha256"],
                "bytes": path.stat().st_size,
                "mime": mime,
            }
        with (
            Image.open(checked(assets[rgb_slot])) as rgb,
            Image.open(checked(row["images"]["keep"])) as keep,
        ):
            if (
                rgb.format != "PNG"
                or rgb.mode != "RGB"
                or rgb.size != grid
                or keep.size != grid
                or keep.mode != "L"
            ):
                raise ValueError(f"RGB and keep mask do not share the exact camera grid: {key}")
            rgb.verify()
            mask = np.asarray(keep) == 255
        depth = _depth(Path(assets[depth_slot]["file"]))
        valid = np.isfinite(depth)
        if (
            depth.shape != mask.shape
            or np.any(valid & ~mask)
            or not valid.any()
            or np.any(depth[valid] <= 0)
        ):
            raise ValueError(
                f"EXR leaks into generated pixels or contains no metric support: {key}"
            )
        if row["role"] == "exterior":
            fixed_centers.append(np.array(row["camera"]["extrinsics"]["position"]))
        views.append(
            {
                "key": key,
                "role": row["role"],
                "source_observation": row["source_observation"],
                "observed": row["images"]["observed"],
                "keep": row["images"]["keep"],
                "depth_slot": depth_slot,
                "camera": row["camera"],
                "camera_to_world_cv": row["camera_to_panda_cv"],
                "screened_depth_fraction": float(valid.mean()),
            }
        )
    if len(fixed_centers) != 2 or np.linalg.norm(fixed_centers[1] - fixed_centers[0]) <= 0.01:
        raise ValueError("need both translated, calibrated exterior anchors")
    return {
        "version": PLAN_VERSION,
        "packet": {"file": str(packet_path), "sha256": digest(packet_path)},
        "case": packet["case"],
        "episode": scene.case,
        "world_frame": scene.world_frame,
        "scene": {"file": str(scene_path), "sha256": digest(scene_path)},
        "world_to_atlas_rotation": to_atlas.tolist(),
        "request": {"posedFrames": frames, "refine": refine},
        "assets": assets,
        "views": views,
    }


def freeze(plan_path, plan):
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    if plan_path.exists() and load(plan_path) != plan:
        raise ValueError("plan is already frozen with different bytes or cameras")
    if not plan_path.exists():
        save(plan_path, plan)
    return plan


def api_key(key_file: Path | None = None) -> str:
    if key_file is None and os.environ.get("WLT_API_KEY", "").strip():
        return os.environ["WLT_API_KEY"].strip()
    path = key_file or KEY_FILE
    if not path.is_file():
        raise ValueError("Atlas requires WLT_API_KEY or a private --key-file")
    if stat.S_IMODE(path.stat().st_mode) & 0o077:
        raise ValueError("Atlas key file must be readable only by its owner")
    value = path.read_text().strip()
    if not value or any(c.isspace() for c in value):
        raise ValueError("Atlas key file must contain one API key")
    return value


class AtlasHTTPError(RuntimeError):
    def __init__(self, status, action):
        self.status = status
        super().__init__(f"Atlas {action} returned HTTP {status}")


def _retry_transfer(action):
    for delay in (1, 3, 7, 15, None):
        try:
            return action()
        except AtlasHTTPError as error:
            if delay is None or error.status not in {408, 429, 500, 502, 503, 504}:
                raise
        except (ConnectionError, TimeoutError):
            if delay is None:
                raise
        time.sleep(delay)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _id(value, label: str) -> str:
    if not isinstance(value, str) or not ID.fullmatch(value):
        raise ValueError(f"Atlas returned an invalid {label}")
    return value


class AtlasClient:
    def __init__(self, key: str):
        self.key = key
        self.transport = build_opener(_NoRedirect())

    def _open(self, url, method, *, action, data=None, headers=None, timeout=120):
        parts = urlsplit(url)
        if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
            raise ValueError("Atlas transfers require an HTTPS URL without credentials")
        try:
            return self.transport.open(
                Request(url, data=data, headers=headers or {}, method=method), timeout=timeout
            )
        except HTTPError as exc:
            raise AtlasHTTPError(exc.code, action) from None
        except (URLError, OSError):
            raise ConnectionError(f"Atlas {action} connection failed") from None

    def json(self, route, method="GET", body=None, *, key=None):
        headers = {"Accept": "application/json", "WLT-Api-Key": self.key}
        if key is not None:
            headers["Idempotency-Key"] = key
        if body is not None:
            headers["Content-Type"] = "application/json"
        data = json.dumps(body, allow_nan=False).encode() if body is not None else None
        with self._open(API + route, method, action=route, data=data, headers=headers) as response:
            return json.load(response)

    def upload(self, path: Path, descriptor: dict):
        method = descriptor["method"]
        if method != "PUT":
            raise ValueError("unexpected Atlas upload method")
        # Never use the authenticated API headers on signed storage URLs.
        headers = {
            name: value
            for name, value in descriptor["headers"].items()
            if name.lower() != "wlt-api-key"
        }
        if not any(name.lower() == "content-length" for name in headers):
            headers["Content-Length"] = str(path.stat().st_size)
        with (
            path.open("rb") as handle,
            self._open(
                descriptor["uploadUrl"], method, action="asset upload", data=handle, headers=headers
            ),
        ):
            pass

    def fetch(self, asset_id: str, path: Path):
        descriptor = self.json(f"/assets/{asset_id}:createReadUrl", "POST")
        sibling = path.with_suffix(".partial")
        with (
            self._open(descriptor["readUrl"], "GET", action="asset download") as response,
            sibling.open("wb") as out,
        ):
            total = 0
            for block in iter(lambda: response.read(1 << 20), b""):
                total += len(block)
                if total > 1 << 30:
                    raise ValueError("Atlas asset exceeds the 1 GiB download limit")
                out.write(block)
        sibling.replace(path)

    def download(self, asset_id: str, path: Path):
        target = path.with_suffix(".unverified")
        self.fetch(asset_id, target)
        with target.open("rb") as out:
            header = out.read(4)
        if not (header.startswith(b"\x1f\x8b") or header == b"NGSP"):
            raise ValueError("Atlas output does not have an SPZ header")
        target.replace(path)


def _upload_assets(client, plan, state, checkpoint):
    def finish(prefix, path, entry):
        # The previous process may have completed storage before its local checkpoint.
        remote = client.json(prefix)
        if remote.get("state") == "READY":
            return remote
        info = {"contentType": entry["mime"], "contentLength": entry["bytes"]}
        destination = client.json(prefix + ":createUploadUrl", "POST", info)
        try:
            client.upload(path, destination)
        except AtlasHTTPError as error:
            if error.status != 412:
                raise
            # Storage already has this immutable upload, e.g. after a lost PUT receipt.
            # Atlas still checks that the stored object is valid before marking it READY.
        return client.json(prefix + ":completeUpload", "POST", {})

    receipts = state["assets"]
    for slot, entry in plan["assets"].items():
        path = checked(entry)
        if slot in receipts and receipts[slot]["ready"]:
            continue
        asset = receipts.get(slot)
        if asset is None:
            created = client.json("/assets", "POST", {"asset": {"displayName": path.name}})
            asset = {
                "assetId": _id(created.get("id"), "asset ID"),
                "sha256": entry["sha256"],
                "ready": False,
            }
            receipts[slot] = asset
            checkpoint()
        prefix = f"/assets/{asset['assetId']}"
        remote = _retry_transfer(partial(finish, prefix, path, entry))
        if remote.get("state") != "READY":
            raise RuntimeError(f"Atlas did not mark {slot} READY")
        asset["ready"] = True
        checkpoint()


def _bind_request(plan, assets):
    if "posed_receipt" in plan:
        from demo2eval.adapters.atlas_formal import rebuild_request

        receipt = load(checked(plan["posed_receipt"]))
        expected = rebuild_request(receipt["result"])
        if expected != plan["request"]:
            raise ValueError("formal reconstruction no longer matches the admitted pose result")
        return expected
    request = json.loads(json.dumps(plan["request"]))
    posed = "posedFrames" in request
    for frame in request["posedFrames" if posed else "frames"]:
        refs = (
            [frame["imageAsset"], frame["depth"]["depthAsset"]] if posed else [frame["imageAsset"]]
        )
        for ref in refs:
            slot = ref["assetId"]
            asset = assets[slot]
            if not asset["ready"] or asset["sha256"] != plan["assets"][slot]["sha256"]:
                raise ValueError(f"wrong or incomplete Atlas upload receipt: {slot}")
            ref["assetId"] = _id(asset.get("assetId"), "asset ID")
    return request


def _reuse_draft_assets(client, plan, state, checkpoint):
    if "admitted_draft" not in plan or "submission" in state:
        return
    evidence = plan["admitted_draft"]
    for entry in evidence.values():
        checked(entry)
    draft = load(checked(evidence["state"]))
    for slot, current in plan["assets"].items():
        if slot in state["assets"]:
            continue
        receipt = draft["assets"][slot]
        if not receipt["ready"] or receipt["sha256"] != current["sha256"]:
            raise ValueError("refinement receipt does not match the prepared RGBD input")
        identity = _id(receipt["assetId"], "asset ID")
        try:
            metadata = _retry_transfer(partial(client.json, f"/assets/{identity}"))
        except AtlasHTTPError as error:
            if error.status != 404:
                raise
            continue
        if metadata.get("state") == "READY":
            state["assets"][slot] = receipt
            checkpoint()


def _poll(client, op_id, waiting_s):
    deadline = time.monotonic() + waiting_s
    while True:
        try:
            cursor = client.json(f"/operations/{op_id}")
        except AtlasHTTPError as exc:
            if exc.status not in {429, 500, 502, 503, 504}:
                raise
        except ConnectionError:
            pass
        else:
            if cursor.get("done") is True:
                return cursor
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Atlas operation {op_id} still awaiting a terminal response; resume this plan"
            )
        time.sleep(min(8, max(0, deadline - time.monotonic())))


def run(
    plan_path: Path,
    client: AtlasClient,
    *,
    estimated_credits: int,
    credit_budget: int,
    wait_s: float = 1800,
) -> dict:
    """Resume the same staged operation; keep IDs and hashes but never signed URLs."""
    if not math.isfinite(wait_s) or wait_s <= 0:
        raise ValueError("positive Atlas wait time required")
    if not 0 < estimated_credits <= credit_budget:
        raise ValueError("positive Atlas estimate must fit inside the authorized credit budget")
    plan_path = plan_path.resolve()
    plan = load(plan_path)
    version = plan.get("version")
    if version not in {PLAN_VERSION, POSE_VERSION, "arise-atlas-operation-1", "arise-atlas-pose-1"}:
        raise ValueError("run requires a prepared Atlas operation")
    pose = version.endswith("-pose-1")
    namespace = version.split("-", 1)[0]
    endpoint = POSE_POST if pose else POST
    checked(plan["packet"])
    checked(plan["scene"])
    plan_sha = digest(plan_path)
    path = plan_path.with_name(plan_path.stem + ".state.json")
    output = plan_path.with_name(plan_path.stem + ".spz")
    with plan_path.with_name(plan_path.stem + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = load(path) if path.exists() else {"plan_sha256": plan_sha, "assets": {}}
        if state["plan_sha256"] != plan_sha:
            raise ValueError("cannot resume an Atlas operation with changed inputs")
        budget = {"estimated_credits": estimated_credits, "credit_budget": credit_budget}
        if state.setdefault("authorization", budget) != budget:
            raise ValueError("resume the Atlas operation with its original credit authorization")
        if "result" in state:
            if pose:
                for frame in state["result"]["frames"]:
                    checked(frame["imageAsset"])
                    checked(frame["depth"]["depthAsset"])
            else:
                checked(state["result"])
            return state

        def checkpoint():
            save(path, state)

        if "operation_id" not in state:
            checkpoint()
            _reuse_draft_assets(client, plan, state, checkpoint)
            _upload_assets(client, plan, state, checkpoint)
            body = _bind_request(plan, state["assets"])
            fingerprint = (
                json.dumps([endpoint, body], sort_keys=True)
                if pose
                else json.dumps(body, sort_keys=True)
            )
            dedup = hashlib.sha256(fingerprint.encode()).hexdigest()
            key = f"{namespace}-{dedup}"
            submission = state.setdefault("submission", {"at": time.time(), "key": key})
            if submission["key"] != key or time.time() - submission["at"] > 20 * 3600:
                raise RuntimeError(
                    "uncertain Atlas submission is outside the automatic retry window"
                )
            checkpoint()
            started = client.json(endpoint, "POST", body, key=submission["key"])
            state["operation_id"] = _id(started.get("id"), "operation ID")
            checkpoint()

        terminal = _poll(client, state["operation_id"], wait_s)
        if terminal.get("error") is not None:
            state["failed"] = True
            checkpoint()
            raise RuntimeError(f"Atlas operation {state['operation_id']} failed at the provider")
        result = terminal["response"]
        if pose:
            from demo2eval.adapters.atlas_formal import materialize_pose

            state["result"] = materialize_pose(client, plan, state, result, path)
            checkpoint()
            return state
        if plan["request"]["refine"]:
            groups = result["refinedSplats"]
            entry = groups[min(groups, key=int)]
        else:
            entry = result["draftSplat"]
        asset_id = _id(entry.get("assetId"), "output asset ID")
        _retry_transfer(lambda: client.download(asset_id, output))
        state["result"] = {"assetId": asset_id, "file": str(output), "sha256": digest(output)}
        checkpoint()
        return state
