"""Small evidence-linked learning queue backed by the existing append-only ledger."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import Field

from arise.domain.contracts import Contract
from arise.runtime.store import Store


def _legacy_identity(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:24]


class MethodOpportunity(Contract):
    kind: Literal[
        "recurring-defect", "plateau", "repeated-cost", "useful-repair", "review-hypothesis"
    ]
    family: str = Field(min_length=3)
    component: str = Field(min_length=3)
    observation: str = Field(min_length=8)
    evidence: tuple[str, ...] = Field(min_length=1, max_length=12)
    proposed_test: str = Field(min_length=8)
    applicability: str = Field(min_length=8)

    @property
    def identity(self) -> str:
        return hashlib.sha256(
            json.dumps([self.family.strip().casefold(), self.component.strip().casefold()]).encode()
        ).hexdigest()[:24]


def collect_opportunities(path: Path, experiments: tuple[str, ...]) -> list[dict]:
    """Reduce measured trials and explicit proposals; technical failures are not hypotheses."""
    results = {}
    with Store(path) as store:
        for experiment in experiments:
            events = store.db.execute(
                "SELECT id,kind,detail FROM events WHERE entity=? AND "
                "kind IN ('method_opportunity','recursion') ORDER BY id",
                (experiment,),
            ).fetchall()
            trials = []
            for event in events:
                row = json.loads(event["detail"])
                if row.get("final_test") or row.get("split") == "test":
                    continue
                if event["kind"] == "method_opportunity":
                    payload = row.get("opportunity", row)
                    proposal = MethodOpportunity.model_validate(payload)
                    results[event["id"]] = {
                        "id": proposal.identity,
                        "experiment": experiment,
                        "opportunity": proposal.model_dump(mode="json"),
                        "legacy_ids": [_legacy_identity(proposal.model_dump(mode="json"))],
                        "support": [
                            {
                                "event": event["id"],
                                "kind": "proposal",
                                "evidence": proposal.evidence,
                                "review_id": row.get("review_id"),
                                "review_decision": row.get("review_decision"),
                            }
                        ],
                    }
                else:
                    trials.append({**row, "event": event["id"]})
            measured = [
                r
                for r in trials
                if r.get("measurement_valid", r.get("reconstruction_valid")) is True
            ]
            for i, row in enumerate(measured):
                comparison = row.get("progress_comparison", {})
                kind = "useful-repair" if comparison.get("improved") else "plateau"
                intent = row.get("intent", {})
                defect = intent.get("defect", "")
                if not defect or (kind == "plateau" and i == 0):
                    continue
                family = defect.strip().casefold()
                component = row.get("stage", "source-quality")
                comparable = [
                    r
                    for r in measured[: i + 1]
                    if r.get("intent", {}).get("defect", "").strip().casefold() == family
                ]
                costs = [r.get("elapsed_s") for r in comparable]
                if (
                    kind == "plateau"
                    and len(costs) >= 2
                    and all(isinstance(c, (int, float)) and c > 0 for c in costs[-2:])
                ):
                    kind = "repeated-cost"
                opportunity = MethodOpportunity(
                    kind=kind,
                    family=family,
                    component=component,
                    observation=defect,
                    evidence=(f"{experiment}:candidate:{row['candidate']}",),
                    proposed_test=intent.get("next_step")
                    or "Compare the unchanged parent and one bounded repair",
                    applicability="Observed fitting defect; transfer remains unmeasured",
                )
                results[row["event"]] = {
                    "id": opportunity.identity,
                    "experiment": experiment,
                    "opportunity": opportunity.model_dump(mode="json"),
                    "legacy_ids": [_legacy_identity(opportunity.model_dump(mode="json"))],
                    "support": [
                        {
                            "event": row["event"],
                            "kind": "measurement",
                            "candidate": row["candidate"],
                            "improved": comparison.get("improved"),
                            "change": intent.get("change"),
                            "elapsed_s": row.get("elapsed_s"),
                            "counterexamples": comparison.get("regressions", []),
                        }
                    ],
                }
    # Merge a recurring cause across sources while keeping each supporting measurement.
    grouped = {}
    for row in results.values():
        proposal = row["opportunity"]
        key = (proposal["family"].strip().casefold(), proposal["component"].strip().casefold())
        if key not in grouped:
            grouped[key] = {**row, "experiments": [row["experiment"]]}
            continue
        merged = grouped[key]
        merged["experiments"] = sorted(set([*merged["experiments"], row["experiment"]]))
        previous = merged["opportunity"]
        previous["evidence"] = sorted(set([*previous["evidence"], *proposal["evidence"]]))[:12]
        merged["support"].extend(row["support"])
        if proposal["kind"] == "useful-repair":
            previous["kind"] = "useful-repair"
        elif len(merged["experiments"]) > 1 and previous["kind"] != "useful-repair":
            previous["kind"] = "recurring-defect"
        merged["legacy_ids"] = sorted(
            set([*merged["legacy_ids"], *row["legacy_ids"], _legacy_identity(previous)])
        )
    for row in grouped.values():
        # Evidence and measured outcomes change the revision; prose and replayed events do not.
        measured = sorted(
            {
                (
                    item.get("candidate"),
                    item.get("improved"),
                    tuple(map(str, item.get("counterexamples", ()))),
                )
                for item in row["support"]
                if item["kind"] == "measurement"
            }
        )
        row["revision"] = hashlib.sha256(
            json.dumps(
                [
                    sorted(
                        set(row["opportunity"]["evidence"])
                        | {ref for item in row["support"] for ref in item.get("evidence", ())}
                    ),
                    measured,
                ],
                sort_keys=True,
            ).encode()
        ).hexdigest()[:24]
    return sorted(
        grouped.values(),
        key=lambda r: (
            r["opportunity"]["kind"] != "useful-repair",
            not any(
                s.get("review_id")
                and (s.get("review_decision") or {}).get("decision") in {"adopt", "partial"}
                for s in r["support"]
            ),
            -len(r["opportunity"]["evidence"]),
            r["id"],
        ),
    )
