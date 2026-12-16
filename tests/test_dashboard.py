import json

from demo2eval.dashboard import export_report
from demo2eval.dashboard.runs import detail
from demo2eval.runtime.provenance import digest


def test_snapshot_escapes_captured_text(tmp_path):
    run = dict(status="paused", task="</script>演示", plan={}, cameras={}, rounds=[])
    (tmp_path / "run.json").write_text(json.dumps(run))
    path = tmp_path / "offline.html"
    export_report([tmp_path], path)
    text = path.read_text()
    assert "window.snapshot=" in text and "</script>演示" not in text
    assert 'src="/app.js"' not in text


def test_motion_and_camera_clock(tmp_path):
    folder = tmp_path / "rounds/001"
    folder.mkdir(parents=True)
    file = folder / "visual.yaml"
    file.write_text("views: {top: {clock_error_max_s: 0.003, source_frames: 3}}")
    obj = dict(initial_m=[0, 0, 0.1], final_m=[0.03, 0.04, 0.1], z_range_m=[0, 0.125])
    row = dict(
        number=1,
        physics={"trace_summary": {"objects": {"block": obj}}},
        visual={"views": {"top": {"frames": 3}}},
        artifacts={"visual.yaml": digest(file)},
    )
    (tmp_path / "run.json").write_text(
        json.dumps(dict(status="finished", task="lift", rounds=[row]))
    )
    result = detail(tmp_path)["rounds"][0]
    motion = result["physics"]["objects"]["block"]
    assert round(motion["lift_mm"]) == 25 and motion["displacement_mm"] == 50
    assert result["visual"]["views"]["top"]["clock_error_max_s"] == 0.003
    file.write_text("views: {}")
    assert "clock_error_max_s" not in detail(tmp_path)["rounds"][0]["visual"]["views"]["top"]
