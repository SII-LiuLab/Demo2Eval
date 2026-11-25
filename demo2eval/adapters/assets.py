"""Read the local AffordCraft index and its existing download manifest."""

from __future__ import annotations

import csv
import json
import shutil
import tarfile
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

LIBRARIES = {
    "objaverse_v1": "objaverse",
    "google_scanned_objects": "gso",
    "ycb_dataset": "ycb",
    "partnet_mobility": "partnet",
}


class AffordCraftLibrary:
    """Library-specific paths, with extraction limited to a requested source object."""

    def __init__(
        self, index: Path, root: Path, manifest: Path | None = None, *, cache: Path | None = None
    ):
        self.root = root.resolve()
        self.cache = cache
        with index.open(newline="") as stream:
            self.rows = list(csv.DictReader(stream))
        document = json.loads((manifest or self.root / "manifest.json").read_text())
        self.files = {(x["library"], x["id"]): x for x in document["files"]}

    def _entry(self, row):
        return self.files[(LIBRARIES[row["library"]], row["source_object"])]

    def _source(self, entry):
        path = (self.root / entry["path"]).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("asset path must stay within the selected library root")
        return path

    def source_file(self, candidate_id: str) -> Path:
        row = next((r for r in self.rows if r["candidate_id"] == candidate_id), None)
        if row is None:
            raise ValueError("unknown asset candidate: " + candidate_id)
        return self._source(self._entry(row))

    def search(self, category: str, limit: int = 10, library: str | None = None) -> list[dict]:
        if limit < 1:
            raise ValueError("limit must be positive")
        result = []
        for row in self.rows:
            if (LIBRARIES[row["library"]], row["source_object"]) not in self.files:
                continue  # A partial local cache does not promise the full public inventory.
            if row["category"].casefold() != category.casefold() or (
                library and row["library"] != library
            ):
                continue
            result.append({**row, "source": str(self._source(self._entry(row)))})
            if len(result) == limit:
                break
        return result

    def resolve(self, candidate_id: str) -> dict:
        row = next((r for r in self.rows if r["candidate_id"] == candidate_id), None)
        if row is None:
            raise ValueError(f"unknown asset candidate: {candidate_id}")
        source = self._source(self._entry(row))
        if source.suffix.lower() == ".glb":
            return {
                **row,
                "source": str(source),
                "kind": "rigid_mesh",
                "up_axis": "y",
                "units_evidence": "source units unknown; prepare into declared metric bounds",
            }
        if Path(candidate_id).name != candidate_id or candidate_id in {".", ".."}:
            raise ValueError("candidate ID must be a local directory name")
        cache = self.cache or self.root / ".demo2eval-cache"
        cache.mkdir(parents=True, exist_ok=True)
        destination = cache / candidate_id
        prefix = (
            PurePosixPath(row["source_object"]) if row["library"] == "partnet_mobility" else None
        )
        if not destination.exists():
            scratch = Path(tempfile.mkdtemp(prefix=candidate_id + "-", dir=cache))
            try:

                def copy(name, stream):
                    relative = PurePosixPath(name)
                    if relative.is_absolute() or ".." in relative.parts:
                        raise ValueError("archive resource escapes its asset directory")
                    if prefix is not None and not relative.is_relative_to(prefix):
                        return
                    target = scratch / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("wb") as output:
                        shutil.copyfileobj(stream, output)

                if zipfile.is_zipfile(source):
                    with zipfile.ZipFile(source) as bundle:
                        for item in bundle.infolist():
                            if not item.is_dir():
                                with bundle.open(item) as stream:
                                    copy(item.filename, stream)
                else:
                    with tarfile.open(source) as bundle:
                        for item in bundle:
                            if item.isfile():
                                with bundle.extractfile(item) as stream:
                                    copy(item.name, stream)
                            elif item.issym() or item.islnk():
                                raise ValueError("asset archives require regular resources")
                scratch.rename(destination)
            finally:
                if scratch.exists():
                    shutil.rmtree(scratch)
        urdfs = sorted(destination.rglob("mobility.urdf")) or sorted(
            destination.rglob("object.urdf")
        )
        visuals = sorted(destination.rglob("visual_geometry.obj"))
        if not visuals and row["library"] == "ycb_dataset":
            visuals = sorted(destination.rglob("textured.obj"))
        selected = visuals[0] if visuals else urdfs[0] if urdfs else None
        if selected is None:
            raise ValueError(f"no supported visual mesh or URDF in {candidate_id}")
        return {
            **row,
            "source": str(selected),
            "urdf": str(urdfs[0]) if urdfs else None,
            "kind": "rigid_mesh" if visuals else "articulated_urdf",
            "up_axis": "z" if row["library"] == "google_scanned_objects" else None,
            "units_evidence": (
                "library convention, not independent metrology; metric preparation required"
            ),
        }
