"""Evidence-backed route selection and distinct task/capability promotion boundaries."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np

from arise.domain.contracts import EvidenceBundle, SceneSpec
from arise.runtime.layout import package_root
from arise.runtime.provenance import digest
from arise.runtime.store import Store


def implementation_version(archive: Path | None = None) -> str:
    if archive is None:
        package = package_root()
        files = {str(p.relative_to(package)): digest(p) for p in package.rglob("*.py")}
    else:
        with zipfile.ZipFile(archive) as source:
            roots = [
                prefix
                for prefix in ("project/arise/", "project/src/arise/")
                if any(name.startswith(prefix) for name in source.namelist())
            ]
            if len(roots) != 1:
                raise ValueError("job archive must contain one unambiguous executed package")
            prefix = roots[0]
            files = {
                name[len(prefix) :]: hashlib.sha256(source.read(name)).hexdigest()
                for name in source.namelist()
                if name.startswith(prefix) and name.endswith(".py")
            }
        if not files:
            raise ValueError("job archive contains no executed ARISE source")
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def routes(
    evidence: EvidenceBundle, available: dict[str, dict], object_classes: tuple[str, ...]
) -> list[dict]:
    proposals = []
    regular = {"box", "cylinder", "bucket", "coin_bin", "coin_holder"}
    if set(object_classes).issubset(regular):
        proposals.append(
            {
                "method": "parameterized_geometry",
                "basis": "regular geometry and metric robot evidence",
                "replace_if": ["independent silhouettes disagree", "contact cavity fails"],
            }
        )
    proposals.append(
        {
            "method": "asset_search",
            "basis": "existing assets may constrain hidden structure",
            "replace_if": ["identity or scale mismatch", "unsupported collision geometry"],
        }
    )
    if available.get("sam3", {}).get("inference_verified"):
        proposals.append(
            {
                "method": "multiview_hybrid",
                "basis": "validated masks plus motion and CAD constraints",
                "replace_if": ["registration inconsistent", "unobserved surfaces affect contact"],
            }
        )
    if available.get("hunyuan-omni", {}).get("inference_verified"):
        proposals.append(
            {
                "method": "generated_shape_prior",
                "basis": "observed shape is not explained by simpler candidates",
                "replace_if": ["measured geometry violated", "cavity or scale invalid"],
            }
        )
    return proposals


class Experiment:
    def __init__(self, ledger: Path, scoring: str):
        self.ledger = ledger
        self.scoring = scoring

    def propose(
        self,
        scene: SceneSpec,
        source: Path,
        basis: str,
        change: str,
        parent: str | None = None,
        kind: str = "task",
        depth: int = 0,
        run_id: str | None = None,
    ) -> str:
        source_version = digest(source)
        versions = {"scene": scene.version, "source": source_version}
        if run_id is not None:
            with Store(self.ledger) as store:
                row = store.db.execute(
                    "SELECT result,state FROM runs WHERE id=?", (run_id,)
                ).fetchone()
            if row is None or row["state"] != "completed":
                raise ValueError("candidate provenance needs a completed tool job")
            result = json.loads(row["result"])
            archive = self.ledger.parent / "runs" / run_id / "source.zip"
            if not archive.is_file() or digest(archive) != result.get("source_archive_sha256"):
                raise ValueError("executed source archive failed verification")
            if source_version not in result.get("inputs", {}).values():
                raise ValueError("candidate scene was not an input of the cited job")
            versions["implementation"] = implementation_version(archive)
            versions["inputs"] = hashlib.sha256(
                json.dumps(result["inputs"], sort_keys=True).encode()
            ).hexdigest()
            versions["evidence_run"] = run_id
        else:
            versions["implementation"] = implementation_version()
        # Repeated runs share a candidate; different code or assets cannot share one.
        identity_data = {k: v for k, v in versions.items() if k != "evidence_run"}
        identity = hashlib.sha256(
            json.dumps([identity_data, self.scoring, kind], sort_keys=True).encode()
        ).hexdigest()[:16]
        with Store(self.ledger) as s:
            if s.db.execute("SELECT id FROM candidates WHERE id=?", (identity,)).fetchone() is None:
                s.candidate(
                    identity,
                    parent,
                    kind,
                    self.scoring,
                    {
                        "change": change,
                        "basis": basis,
                        "scope": scene.case if kind == "task" else "declared cross-case capability",
                        "versions": versions,
                        "source": str(source),
                    },
                    depth,
                )
        return identity

    def record(self, identity: str, case: str, split: str, report: dict):
        with Store(self.ledger) as s:
            s.evaluate(identity, case, split, self.scoring, report)

    def choose(self, candidates: list[tuple[str, dict]]) -> str | None:
        admissible = [
            (identity, r)
            for identity, r in candidates
            if r.get("hard_constraints") is True
            and r.get("task_success") is True
            and r.get("fidelity_errors")
            and np.isfinite(r["fidelity_errors"]).all()
            and r.get("event_f1") is not None
            and np.isfinite(r["event_f1"])
        ]
        if not admissible:
            return None

        # Task/events precede fidelity; costs break equivalent-quality ties.
        def key(item):
            r = item[1]
            fidelity = r.get("fidelity_errors", [])
            return (
                1 - r["event_f1"],
                max(fidelity),
                r.get("cost_s", np.inf),
            )

        return min(admissible, key=key)[0]

    def stagnated(self, case: str, rounds: int = 2) -> bool:
        with Store(self.ledger) as s:
            rows = s.db.execute(
                'SELECT result FROM evaluations WHERE case_id=? AND split="validation" '
                "ORDER BY created DESC LIMIT ?",
                (case, rounds),
            ).fetchall()
        return len(rows) == rounds and all(
            not json.loads(r[0]).get("improved", False) for r in rows
        )
