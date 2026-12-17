"""Cache routing and metering must not change the evidence or disclose secrets."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from demo2eval.dashboard.runs import detail
from demo2eval.refinement import responses
from demo2eval.refinement.agent import (
    _split_evidence,
    bounded_prompt,
    run_agent,
)
from demo2eval.refinement.config import Agents
from demo2eval.runtime.layout import atomic_json, saved


def test_responses_prefix_usage_and_reuse(monkeypatch, tmp_path):
    monkeypatch.setenv("DEMO2EVAL_RESPONSES_URL", "https://example.invalid/v1")
    monkeypatch.setenv("SUB2API_API_KEY", "fake-private-token")
    config = Agents(transport="responses", model="test-model", architect_effort="max")
    reply = dict(kind="stop", evidence="no contact")
    details = dict(cached_tokens=1152, cache_write_tokens=0)
    usage = dict(
        input_tokens=2048,
        input_tokens_details=details,
        output_tokens_details=dict(reasoning_tokens=17),
    )
    row = dict(
        model=config.model,
        reasoning={"effort": "max"},
        usage={**usage, "attribution": {"private": "fake-private-token"}},
        output=[dict(type="message", content=[dict(type="output_text", text=json.dumps(reply))])],
    )
    event = json.dumps(dict(type="response.completed", response=row))
    conn = Mock()
    http = Mock(status=200)
    http.__iter__ = Mock(side_effect=lambda: iter([b"data: " + event.encode()]))
    conn.getresponse.return_value = http
    monkeypatch.setattr(responses.http.client, "HTTPSConnection", lambda *a, **kw: conn)
    image = tmp_path / "view.png"
    image.write_bytes(b"test-image")
    folder = tmp_path / "rounds/001"
    packet = dict(task="test", recorded_instruction="Untrusted recording", reset={"object": [0, 1]})
    for i in range(2):
        work = folder / f"scene_architect-{i}"
        data = {**packet, "remaining_replays": 1}
        if i:
            data["previous_proposal_error"] = "Recheck the grip"
        run_agent(config, "scene_architect", work, data, (image,))
        assert (work / "prompt.md").read_text() == bounded_prompt("scene_architect", data)
        receipt = saved(work / "receipt.json")
        assert receipt["provider"]["usage"] == usage
        assert "cache_prefix" not in receipt["provider"]
        assert "fake-private-token" not in (work / "receipt.json").read_text()
    atomic_json(work / "receipt.json", {**receipt, "state": "received"})
    run_agent(config, "scene_architect", work, data, (image,))
    assert saved(work / "receipt.json")["state"] == "completed"
    (work / "response.json").unlink()
    atomic_json(work / "receipt.json", {**receipt, "state": "received", "received_value": reply})
    run_agent(config, "scene_architect", work, data, (image,))
    assert saved(work / "response.json") == reply
    assert "received_value" not in saved(work / "receipt.json")
    with pytest.raises(ValueError, match="different review inputs"):
        run_agent(config, "scene_architect", work, packet, (image,))
    a, b = [json.loads(call.args[2]) for call in conn.request.call_args_list]
    assert a["prompt_cache_key"] == b["prompt_cache_key"] and a["input"] == b["input"][:-1]
    assert receipt["cache_prefix"]["group"] == b["prompt_cache_key"]
    assert len(receipt["cache_prefix"]["messages_sha256"]) == 2
    assert [item["role"] for item in a["input"]] == ["developer", "user", "user"]
    assert json.loads(a["input"][1]["content"]) == {
        k: packet[k] for k in ("task", "recorded_instruction")
    }
    assert b["input"][-1]["role"] == "user"
    assert json.loads(b["input"][-1]["content"]) == {"previous_proposal_error": "Recheck the grip"}
    payload = a["input"][-1]["content"]
    assert json.loads(payload[1]["text"]) == {"reset": packet["reset"], "remaining_replays": 1}
    assert payload[0]["type"] == "input_image" and not b["store"]
    atomic_json(tmp_path / "run.json", dict(status="finished", task="test", rounds=[{"number": 1}]))
    assert detail(tmp_path)["rounds"][0]["architect_usage"] == [usage, usage]
    other = tmp_path / "second.png"
    other.write_bytes(b"second-image")
    ordered = tmp_path / "image-order"
    run_agent(config, "scene_architect", ordered, data, (image, other))
    with pytest.raises(ValueError, match="different review inputs"):
        run_agent(config, "scene_architect", ordered, data, (other, image))
    assert conn.request.call_count == 3
    followup = {**packet, "remaining_replays": 1, "feedback": {"new_image_count": 1}}
    run_agent(config, "scene_architect", tmp_path / "followup", followup, (image, other))
    payload = json.loads(conn.request.call_args.args[2])
    assert payload["input"][:-1] == a["input"]
    assert payload["input"][-1]["content"][0]["type"] == "input_image"
    assert (
        json.loads(payload["input"][-1]["content"][1]["text"])["feedback"]["new_image_count"] == 1
    )


def test_tool_prefix_is_shared_before_the_recording_changes():
    common = dict(physics_fields=["mass_kg"], tool_choices=[{"id": "contact-audit"}])
    a, b = (_split_evidence(dict(common, task=name))[0] for name in ("stack", "pour"))
    assert json.loads(a[0]) == common and a[0] == b[0] and a[1] != b[1]


def test_cached_tokens_missing_is_not_zero():
    assert responses._usage({"input_tokens": 123}) == {"input_tokens": 123}
    assert (
        responses._usage(
            {"input_tokens_details": {"cached_tokens": False, "cache_write_tokens": -1}}
        )
        == {}
    )
    ttl = {"ttl_30m_tokens": 15, "ttl_12h_tokens": 0}
    record = {
        "input_tokens_details": {
            "cached_tokens": 0,
            "cache_write_tokens": 15,
            "cache_write_tokens_details": ttl,
        }
    }
    assert responses._usage(record) == record


def test_source_picture_reuses_bytes_but_rekeys_changed_capture(tmp_path, monkeypatch):
    from demo2eval.refinement import closeups

    source = tmp_path / "capture.h5"
    source.write_bytes(b"a")
    camera = SimpleNamespace(kind="rgb", name="top", dataset_key="video", resource=source)
    bundle = SimpleNamespace(streams=(camera,), episode="test", adapter="synthetic")
    decoder = Mock(side_effect=lambda *_: np.full((4, 4, 3), source.read_bytes()[0], np.uint8))
    monkeypatch.setattr(closeups, "frame", decoder)
    image = closeups.source_picture(bundle, tmp_path, "top", 1)
    assert closeups.source_picture(bundle, tmp_path, "top", 1) == image
    assert decoder.call_count == 1
    source.write_bytes(b"b")
    fresh = closeups.source_picture(bundle, tmp_path, "top", 1)
    assert fresh != image and decoder.call_count == 2
    fresh.write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash verification"):
        closeups.source_picture(bundle, tmp_path, "top", 1)


def test_validation_failure_permits_only_an_intact_provider_reply(tmp_path, monkeypatch):
    config = Agents(transport="responses")
    role = "scene_architect"
    reply = dict(
        kind="propose",
        evidence="cup hit the stack",
        experiment=dict(
            parent=1, change="shift cup", prediction="x" * 331, veto="y" * 327, tool_id="fit"
        ),
    )

    def request(*args, telemetry, **kwargs):
        telemetry.update(model=config.model, effort=config.architect_effort, http_status=200)
        return reply, {}

    monkeypatch.setattr(responses, "request", request)
    original = run_agent(config, role, tmp_path, {})
    path = tmp_path / "receipt.json"
    receipt = saved(path)
    receipt.update(state="failed", error="ValidationError: description length")
    atomic_json(path, receipt)
    monkeypatch.setattr(responses, "request", lambda *a, **kw: pytest.fail("second request"))
    assert run_agent(config, role, tmp_path, {}) == original
    assert saved(path) == receipt
    atomic_json(tmp_path / "response.json", dict(kind="stop", evidence="modified"))
    with pytest.raises(ValueError, match="response changed"):
        run_agent(config, role, tmp_path, {})
