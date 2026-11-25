from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation
from test_evaluation import body, scene_for

from demo2eval.domain.contracts import TaskSpec
from demo2eval.simulation.predicates import TaskEvaluator


def evaluator(kind):
    scene = scene_for("contain")
    task = TaskSpec(
        name=kind,
        kind=kind,
        objects=("a",),
        active_robot="right",
        predicate_version="moving-pickup-1" if kind == "pickup" else "rotating-press-1",
        stable_s=0.1,
        timeout_s=3,
    )
    return TaskEvaluator(scene.model_copy(update={"task": task}))


def test_pickup_requires_motion_lift_actual_contact_and_hold_then_latches():
    check = evaluator("pickup")
    check.step(0, {"a": body((0, 0, 0))}, True)
    states = {"a": body((0, 0, 0.05))}
    assert not check.step(0.5, states, False, robot_contact_n=1)["success"]
    states["a"] = body((0.02, 0, 0.05))
    assert not check.step(0.6, states, False)["success"]
    assert not check.step(0.7, states, True, robot_contact_n=1)["success"]
    assert not check.step(0.8, states, False, robot_contact_n=1)["success"]
    assert check.step(0.91, states, False, robot_contact_n=1)["success"]
    assert check.step(1, {"a": body((0, 0, 0))}, True)["success"]
    check.reset()
    assert not check.step(1.1, states, False, robot_contact_n=1)["success"]


def test_press_needs_rotation_contact_target_and_downward_motion():
    check = evaluator("press")
    states = {"a": body((0, 0, 0))}
    check.step(0, states, True, tool_position=np.array([0, 0, 0.1]))
    assert not check.step(0.2, states, True, robot_contact_n=1, tool_position=np.array([0, 0, 0]))[
        "success"
    ]
    states["a"] = replace(states["a"], quaternion_xyzw=Rotation.from_euler("z", 0.1).as_quat())
    assert not check.step(0.3, states, True, robot_contact_n=1, tool_position=np.array([1, 0, 0]))[
        "success"
    ]
    assert not check.step(0.4, states, True, tool_position=np.zeros(3))["success"]
    assert not check.step(0.5, states, True, robot_contact_n=1, tool_position=np.zeros(3))[
        "success"
    ]
    assert check.step(0.61, states, True, robot_contact_n=1, tool_position=np.zeros(3))["success"]
    assert check.step(0.7, states, True)["success"]
    assert not check.step(0.8, states, True, hard_constraints=False)["success"]


def test_released_stack_allows_stable_partial_support_without_changing_legacy():
    scene = scene_for("stack")
    states = {"a": body((0, 0, 0.01)), "b": body((0.015, 0, 0.03))}
    legacy = TaskEvaluator(scene)
    legacy.step(0, states, True)
    assert not legacy.step(1, states, True)["success"]
    task = scene.task.model_copy(update={"predicate_version": "released-stack-1"})
    check = TaskEvaluator(scene.model_copy(update={"task": task}))
    check.step(0, states, True)
    assert check.step(1, states, True)["success"]


def test_moving_grasp_stability_is_relative_to_gripper_in_explicit_v2_only():
    legacy = evaluator("pickup")
    scene = scene_for("contain")
    task = legacy.task.model_copy(update={"predicate_version": "moving-pickup-2"})
    current = TaskEvaluator(scene.model_copy(update={"task": task}))
    for check in (legacy, current):
        for t in (0, 0.5, 0.61):
            position = np.array([0.3 * t, 0, 0 if t == 0 else 0.06])
            rotation = Rotation.from_euler("z", t).as_quat()
            state = replace(
                body(position),
                quaternion_xyzw=rotation,
                linear_velocity=np.array([0.3, 0, 0]),
                angular_velocity=np.array([0, 0, 1]),
            )
            result = check.step(
                t,
                {"a": state},
                t == 0,
                robot_contact_n=1,
                tool_position=position,
                tool_quaternion_xyzw=rotation,
            )
        assert result["success"] is (check is current)
    assert current.protocol["velocity_limit_m_s"] == legacy.task.velocity_limit_m_s
    assert current.protocol["stable_s"] == legacy.task.stable_s


def test_moving_grasp_v2_rejects_slip_even_with_lift_and_contact():
    old = evaluator("pickup")
    check = TaskEvaluator(
        scene_for("contain").model_copy(
            update={
                "task": old.task.model_copy(update={"predicate_version": "moving-pickup-2"}),
            }
        )
    )
    check.step(
        0,
        {"a": body((0, 0, 0))},
        True,
        tool_position=np.zeros(3),
        tool_quaternion_xyzw=np.array([0, 0, 0, 1]),
    )
    for t in (0.2, 0.4, 0.6, 0.8):
        result = check.step(
            t,
            {"a": body((t, 0, 0.1))},
            False,
            robot_contact_n=1,
            tool_position=np.zeros(3),
            tool_quaternion_xyzw=np.array([0, 0, 0, 1]),
        )
        assert not result["success"]
