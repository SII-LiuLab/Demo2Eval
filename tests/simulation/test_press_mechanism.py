"""Physical momentary-switch evidence, not task-specific threshold relaxation."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_evaluation import body, scene_for

from demo2eval.domain.contracts import TaskSpec
from demo2eval.simulation.predicates import TaskEvaluator


def judge():
    scene = scene_for("contain")
    task = TaskSpec(
        name="press",
        kind="press",
        objects=("a",),
        active_robot="right",
        predicate_version="rotating-press-2",
        press_joints=("button",),
        stable_s=0.5,
        timeout_s=3,
        press_travel_m=0.002,
        contact_force_min_n=0.1,
        target_radius_m=0.025,
    )
    return TaskEvaluator(scene.model_copy(update={"task": task}))


def observations(rotation=0.1):
    return {
        "a": replace(body((0, 0, 0)), quaternion_xyzw=Rotation.from_euler("z", rotation).as_quat())
    }


def measurement(**changes):
    return [
        {
            "joint": "button",
            "travel_m": 0.0021,
            "robot_contact_n": 0.2,
            "target_distance_m": 0.01,
            **changes,
        }
    ]


def test_momentary_native_activation_requires_unchanged_half_second_confirmation():
    check = judge()
    check.step(0, observations(0), True)
    assert not check.step(0.1, observations(), True, button_measurements=measurement())["success"]
    # The button springs back; the activated device state persists like the real switch.
    assert not check.step(
        0.599, observations(), True, button_measurements=measurement(travel_m=0, robot_contact_n=0)
    )["success"]
    assert check.step(
        0.601, observations(), True, button_measurements=measurement(travel_m=0, robot_contact_n=0)
    )["success"]
    evidence = check.protocol["press_actuation"]["activation_evidence"][0]
    assert evidence["travel_m"] >= 0.002 and evidence["robot_contact_n"] >= 0.1
    assert not check.step(0.7, observations(), True, hard_constraints=False)["success"]


@pytest.mark.parametrize(
    "change",
    [
        {"joint": "other"},
        {"travel_m": 0.001999},
        {"robot_contact_n": 0.0999},
        {"target_distance_m": 0.02501},
    ],
)
def test_nearby_tcp_or_housing_contact_cannot_replace_button_actuation(change):
    check = judge()
    check.step(0, observations(0), True)
    for t in (0.1, 0.8, 1.5):
        result = check.step(
            t,
            observations(),
            True,
            robot_contact_n=100,
            tool_position=np.zeros(3),
            button_measurements=measurement(**change),
        )
        assert not result["success"]


def test_no_rotation_or_no_native_joint_measurement_cannot_activate():
    check = judge()
    for t in (0, 0.5, 1):
        assert not check.step(t, observations(0), True, button_measurements=measurement())[
            "success"
        ]
    check = judge()
    check.step(0, observations(0), True)
    for t in (0.5, 1, 1.5):
        assert not check.step(
            t, observations(), True, robot_contact_n=10, tool_position=np.zeros(3)
        )["success"]
