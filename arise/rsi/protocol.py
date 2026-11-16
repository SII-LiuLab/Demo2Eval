"""Coding-agent decisions with host-owned tools, evidence and completion checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator

from arise.domain.contracts import Contract
from arise.rsi.opportunities import MethodOpportunity
from arise.rsi.tools import ARGUMENTS, ToolCall
from arise.runtime.jobs import JobSpec


class IterationIntent(Contract):
    parent_candidate: str | None = None
    defect: str = Field(min_length=8)
    hypotheses: tuple[str, ...] = Field(min_length=1, max_length=4)
    change: str = Field(min_length=8)
    expected_effect: str = Field(min_length=8)
    next_step: str = Field(min_length=8)
    first_divergence: str | None = None
    working_prefix: tuple[str, ...] = ()
    ruled_out: tuple[str, ...] = ()

    @model_validator(mode="after")
    def competing_hypotheses(self):
        if len({h.strip().lower() for h in self.hypotheses}) != len(self.hypotheses):
            raise ValueError("record distinct competing hypotheses")
        if any(len(h.strip()) < 8 for h in self.hypotheses):
            raise ValueError("hypotheses must explain the observed defect")
        return self


class ReviewDecision(Contract):
    review_id: str = Field(min_length=1, max_length=128)
    decision: Literal["adopt", "reject", "partial"]
    reason: str = Field(min_length=8, max_length=2000)


class ResearchAction(Contract):
    version: Literal["coding-action-1"] = "coding-action-1"
    kind: Literal[
        "tool", "job", "assess", "finish", "handoff", "repair", "return", "backtrack", "review"
    ]
    route: str = Field(
        description="Stable hypothesis or repair route, shared by its retries and candidate "
        "variants. Name the cause being tested, not the assess endpoint. Change it only "
        "for a different source-supported hypothesis; relabeling a retry is not a new route."
    )
    rationale: str
    iteration: IterationIntent | None = None
    opportunity: MethodOpportunity | None = None
    review_decision: ReviewDecision | None = None
    job: JobSpec | None = None
    tool: ToolCall | None = None
    scene: Path | None = None
    initial_state: Path | None = None
    target_stage: Literal["calibration", "physics", "appearance"] | None = None

    @field_validator("route")
    @classmethod
    def stable_route(cls, value):
        return value.strip().casefold()

    @model_validator(mode="after")
    def explicit_action(self):
        if self.opportunity is not None and self.kind not in {"assess", "finish", "handoff"}:
            raise ValueError("learning opportunities accompany assess, finish or handoff only")
        if not self.route.strip() or not self.rationale.strip():
            raise ValueError("research actions need a route and an evidence-based rationale")
        if self.kind == "assess" and self.route == self.kind:
            raise ValueError("assessment route must name the hypothesis, not the assess endpoint")
        if self.kind == "tool":
            if self.tool is None or any((self.job, self.scene, self.initial_state)):
                raise ValueError("a high-level tool action requires only its named tool call")
        elif self.tool is not None:
            raise ValueError("only a tool action may contain a named tool call")
        elif self.kind == "job":
            if self.job is None or self.scene is not None or self.initial_state is not None:
                raise ValueError("a tool action requires only its managed job")
        elif self.kind == "repair":
            if self.target_stage is None or any((self.job, self.scene, self.initial_state)):
                raise ValueError("repair requires a target stage and rationale only")
        elif self.kind in {"handoff", "backtrack", "review"}:
            if any((self.job, self.scene, self.initial_state)):
                raise ValueError("handoff and backtrack require only route and rationale")
        elif self.job is not None or (
            self.kind in {"assess", "finish", "return"} and self.scene is None
        ):
            raise ValueError("assessment and finish require a scene, never a tool job")
        if self.kind == "review" and self.review_decision is not None:
            raise ValueError("a review request cannot decide its own advice")
        if self.kind not in {"repair", "assess"} and self.target_stage is not None:
            raise ValueError("only assessment and repair actions select a feedback focus")
        return self


class BenchmarkNeedsInput(ValueError):
    """A host-owned evidence prerequisite is missing; do not invent a replacement."""


def request_schema(role: str, *, review_enabled: bool = False) -> dict:
    schema = ResearchAction.model_json_schema()
    if not review_enabled:
        schema["properties"]["kind"]["enum"].remove("review")
    if role == "runtime":
        schema["properties"].pop("job")
        schema["properties"]["kind"]["enum"].remove("job")
        schema["$defs"].pop("JobSpec", None)
    return schema


def structured_request_schema(
    tool_names: tuple[str, ...] | None = None, *, review_enabled=False
) -> dict:
    """Disjoint operations prevent irrelevant scene/tool fields on terminal actions."""
    schema = request_schema("runtime", review_enabled=review_enabled)
    variants = []
    for name, model in ARGUMENTS.items():
        if tool_names is not None and name not in tool_names:
            continue
        variants.append(
            {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "name": {"type": "string", "enum": [name]},
                    "arguments": model.model_json_schema(),
                },
                "required": ["name", "arguments"],
            }
        )
    if variants:
        schema["$defs"]["ToolCall"] = {"anyOf": variants}
    else:
        schema["$defs"].pop("ToolCall", None)

    def close(node):
        if isinstance(node, list):
            for value in node:
                close(value)
        elif isinstance(node, dict):
            node.pop("default", None)
            if node.get("format") == "path":
                node.pop("format")
            if "prefixItems" in node:
                # The CLI accepts items-based arrays, not positional tuple schemas.
                # Pydantic still enforces positional types and fixed length on receipt.
                variants = []
                for item in node.pop("prefixItems"):
                    if item not in variants:
                        variants.append(item)
                node["items"] = variants[0] if len(variants) == 1 else {"anyOf": variants}
            if node.get("type") == "object":
                node["additionalProperties"] = False
                node["required"] = list(node.get("properties", {}))
            for value in list(node.values()):
                close(value)

    fields = schema["properties"]
    operations = []
    extras = {
        "tool": {"tool": {"$ref": "#/$defs/ToolCall"}, "iteration": fields["iteration"]},
        "assess": {
            "scene": {"type": "string"},
            "initial_state": fields["initial_state"],
            "iteration": {"$ref": "#/$defs/IterationIntent"},
            "target_stage": fields["target_stage"],
        },
        "finish": {"scene": {"type": "string"}, "initial_state": fields["initial_state"]},
        "return": {"scene": {"type": "string"}, "initial_state": fields["initial_state"]},
        "repair": {
            "target_stage": {"type": "string", "enum": ["calibration", "physics", "appearance"]}
        },
        "handoff": {},
        "backtrack": {},
    }
    if review_enabled:
        extras["review"] = {}
    for kind, specific in extras.items():
        if kind == "tool" and not variants:
            continue
        operations.append(
            {
                "type": "object",
                "properties": {
                    "version": fields["version"],
                    "kind": {"type": "string", "enum": [kind]},
                    "route": fields["route"],
                    "rationale": fields["rationale"],
                    **({"review_decision": fields["review_decision"]} if kind != "review" else {}),
                    **(
                        {"opportunity": fields["opportunity"]}
                        if kind in {"assess", "finish", "handoff"}
                        else {}
                    ),
                    **specific,
                },
            }
        )
    result = {
        "type": "object",
        "properties": {"action": {"anyOf": operations}},
        "$defs": schema["$defs"],
    }
    close(result)
    return result


def decode_action(text: str, *, structured: bool = False) -> ResearchAction:
    payload = json.loads(text)
    if structured:
        if isinstance(payload, dict) and set(payload) == {"action"}:
            payload = payload["action"]
        elif not isinstance(payload, dict) or "kind" not in payload:
            raise ValueError("structured requests contain exactly one action object")
    return ResearchAction.model_validate(payload)
