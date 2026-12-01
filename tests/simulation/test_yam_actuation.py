from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from demo2eval.adapters.backends.asyncsim import AsyncEvaluation, source_inputs
from demo2eval.adapters.robots.yam_station import read_profile
from demo2eval.domain.contracts import RobotSpec
from demo2eval.simulation.yam_actuation import ArmTransaction

PROFILE = Path(__file__).resolve().parents[2] / "configs/robots/yam_station_source_load.yaml"


def test_station_is_opt_in_and_its_bytes_are_an_input(tmp_path):
    settings = AsyncEvaluation(source=tmp_path, controller_python=Path("python"))
    assert "yam_station_profile" not in settings.model_dump(mode="json")
    assert source_inputs(settings) == ()
    selected = AsyncEvaluation(
        source=tmp_path, controller_python=Path("python"), yam_station_profile=PROFILE
    )
    assert source_inputs(selected) == (PROFILE,)
    assert read_profile(PROFILE)[1] == (
        "e5239c7d15beaf8e45932f3fe19753d52de1c4c764f5f14748430a7ee770b636"
    )


@pytest.mark.parametrize("side", ("left", "right"))
@pytest.mark.parametrize("physics_dt", (0.001, 0.002))
def test_hold_separate_sdk_clock_and_consume_previous_feedback(side, physics_dt):
    station, _ = read_profile(PROFILE)
    robot = RobotSpec(
        name=side,
        model="yam",
        joints=tuple(f"joint{i}" for i in range(1, 7)),
        gripper_channels=("opening",),
        initial_joint_rad=(0.0,) * 6,
        initial_gripper=(0.7,),
        control="joint_position",
        provenance={"kind": "estimated", "source": "test"},
    )
    fingers = tuple(
        SimpleNamespace(joint=f"joint{i}", closed=0.0, open=0.0475, curve=(), unit="m")
        for i in (7, 8)
    )
    description = SimpleNamespace(family="yam", arm_joints=robot.joints, fingers=fingers)
    bound = station.load_groups(robot, description)
    assert robot.actuators == () and len(bound.actuators) == 8
    transaction = ArmTransaction(station, bound, description)
    transaction.reset(robot.initial_joint_rad, robot.initial_gripper[0])
    initial = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.03325, 0.03325])
    moved = initial + 0.001
    goal = np.array([0.1, 0.2, 0.01, -0.1, 0.15, 0.05, 0.3])
    transaction.tick(0.0, initial, np.zeros(8))
    transaction.accept(goal, 0.003)
    assert not transaction.clock.due(0.005)
    np.testing.assert_array_equal(transaction.published_position, initial)
    first_tick = np.ceil((1 / station.update_hz) / physics_dt) * physics_dt
    transaction.tick(first_tick, moved, np.ones(8))
    np.testing.assert_array_equal(transaction.feedback.control[0], initial)
    np.testing.assert_array_equal(transaction.published_position, moved)
    assert transaction.clock.report()["skipped_ticks"] == 0
    np.testing.assert_allclose(transaction.feedback.trace[-1], (first_tick, 0.0, first_tick))
    transaction.reset(robot.initial_joint_rad, robot.initial_gripper[0])
    assert transaction.published_position is None
    assert transaction.clock.due(0.0)
