from types import SimpleNamespace

import numpy as np
import pytest


class Body:
    def __init__(self, name):
        self.instance_config = {"label": name}
        self.position = np.zeros(3)
        self.reads = 0

    def get_world_pose(self):
        self.reads += 1
        return self.position.copy(), np.array([1, 0, 0, 0])

    def get_linear_velocity(self):
        return np.array([0.1, 0, 0])

    def get_angular_velocity(self):
        return np.zeros(3)


def test_task_readback_keeps_live_dynamics_without_querying_room_geometry():
    from demo2eval.simulation.state import read_bodies

    coin, container, floor, door = (Body(n) for n in ("coin", "bin", "floor", "door"))
    manager = SimpleNamespace(
        _rigid_and_dynamic_objects=[{"coin": coin}],
        _geometry_objects=[{"bin": container, "floor": floor, "door": door}],
    )
    first = read_bodies(manager, ("coin", "bin"))
    assert set(first) == {"coin", "bin"}
    assert floor.reads == door.reads == 0
    coin.position[2] = 0.2
    second = read_bodies(manager, ("coin", "bin"))
    assert second["coin"].position[2] == 0.2 and first["coin"].position[2] == 0
    assert np.array_equal(second["coin"].quaternion_xyzw, [0, 0, 0, 1])
    assert coin.reads == container.reads == 2
    assert set(read_bodies(manager)) == {"coin", "bin", "floor", "door"}
    with pytest.raises(ValueError, match="unknown body"):
        read_bodies(manager, ("coin", "unknown"))
    # Invalid selection must fail before a partial sensor read can be mistaken for a full one.
    assert coin.reads == 3
