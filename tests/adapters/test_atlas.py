"""One Atlas credit and interrupted-submission regression, without service access."""

import pytest

from demo2eval.adapters import atlas
from demo2eval.runtime.provenance import digest


def test_uncertain_atlas_submit_reuses_the_same_key(tmp_path):
    source = tmp_path / "local-input.json"
    source.write_text("{}")
    resource = {"file": str(source), "sha256": digest(source)}
    plan = tmp_path / "plan.json"
    atlas.freeze(
        plan,
        {
            "version": atlas.PLAN_VERSION,
            "packet": resource,
            "scene": resource,
            "request": {"posedFrames": [], "refine": False},
            "assets": {},
        },
    )
    keys = []

    class Provider:
        def json(self, route, method="GET", body=None, *, key=None):
            if route == atlas.POST:
                assert method == "POST"
                keys.append(key)
                if len(keys) == 1:
                    raise ConnectionError("response lost after acceptance")
                return {"id": "operation-1"}
            assert route == "/operations/operation-1"
            return {"done": True, "response": {"draftSplat": {"assetId": "field-1"}}}

        def download(self, identity, destination):
            assert identity == "field-1"
            destination.write_bytes(b"NGSP")

    with pytest.raises(ValueError, match="credit budget"):
        atlas.run(plan, Provider(), estimated_credits=9, credit_budget=8)
    assert not keys
    with pytest.raises(ConnectionError, match="response lost"):
        atlas.run(plan, Provider(), estimated_credits=8, credit_budget=8)
    result = atlas.run(plan, Provider(), estimated_credits=8, credit_budget=8)
    assert result["operation_id"] == "operation-1"
    assert len(keys) == 2 and keys[0] == keys[1] and keys[0].startswith("demo2eval-")
    assert result == atlas.run(plan, Provider(), estimated_credits=8, credit_budget=8)
    assert len(keys) == 2
