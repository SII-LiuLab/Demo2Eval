"""Independent, explicitly launched Codex review of selected fitting images."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import Field

from arise.domain.contracts import Contract
from arise.domain.evaluation import AgentReview, ResourcePin
from arise.rsi.agent import CodexConfig, CodexSession, stage_review_images
from arise.runtime.config import resolve_document
from arise.runtime.provenance import digest


class ReviewRequest(Contract):
    scope: str
    question: str = Field(min_length=8)
    images: tuple[ResourcePin, ...] = Field(min_length=1, max_length=10)
    labels: tuple[str, ...] = Field(min_length=1)


def run_review(
    workbench: Path,
    agent: Path,
    source: Path,
    experiment: str,
    *,
    allow_images: bool,
) -> dict:
    if not allow_images:
        raise ValueError("image review needs the run's explicit selected-image authorization")
    request = ReviewRequest.model_validate_json(source.read_text())
    if len(request.labels) != len(request.images):
        raise ValueError("each reviewed image requires its own source/candidate identity")
    paths = tuple((source.parent / pin.path).resolve() for pin in request.images)
    if any(
        not p.is_file() or digest(p) != pin.sha256
        for p, pin in zip(paths, request.images, strict=True)
    ):
        raise ValueError("selected review images changed")
    directory = workbench.resolve() / "agents" / experiment
    directory.mkdir(parents=True, exist_ok=True)
    images = stage_review_images(paths, directory)
    schema = AgentReview.model_json_schema()
    schema["required"] = list(schema["properties"])
    for value in schema["properties"].values():
        value.pop("default", None)
    schema_path, output = directory / "review-schema.json", directory / "review.json"
    schema_path.write_text(json.dumps(schema))
    session = CodexSession(workbench, CodexConfig.model_validate(resolve_document(agent)[0]))
    prompt = (
        "You are an independent image reviewer, not the scene constructor. Read only the "
        "explicitly supplied images and this brief. Do not run simulation, edit a candidate, "
        "or inspect hidden evaluation data. Identify visible defects, competing explanations "
        "and one cheap discriminating test. An image cannot prove dynamics, task success, "
        "metric geometry or real/sim SR equivalence. Keep unknown facts unknown. "
        "Return only the requested AgentReview JSON.\n"
        + json.dumps(
            {
                "scope": request.scope,
                "question": request.question,
                "images": list(zip(request.labels, map(str, images), strict=True)),
            }
        )
    )
    response = session.run(
        experiment,
        directory,
        prompt,
        (source, schema_path, *images),
        images=images,
        output=output,
        schema=schema_path,
    )
    if not response["completed"] or not output.is_file():
        return {"state": "failed", "error": response["error"], "session": response["session"]}
    review = AgentReview.model_validate_json(output.read_text())
    if review.scope != request.scope:
        raise ValueError("reviewer changed the evidence scope")
    return {
        "state": "completed",
        "review": review.model_dump(mode="json"),
        "session": response["session"],
        "elapsed_s": response["elapsed_s"],
        "usage": response["usage"],
        "report": str(output),
    }
