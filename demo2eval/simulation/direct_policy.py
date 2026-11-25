"""Explicit direct joint-position deployment for arbitrary named embodiments.

Keeps the legacy RoboDojo teleoperation/ramp deployment separate. This adapter is
selected only by an explicit direct protocol; it does not identify real controls.
"""

from __future__ import annotations

import numpy as np

from demo2eval.domain.timing import EvaluationTiming


class DirectPolicyEnvironment:
    def __init__(self, task, client, config, directory, driver):
        self.task, self.model_client, self.config = task, client, config
        self.eval_cfg, self.driver = config.eval_cfg, driver
        self.save_dir = str(directory / "policy-video")
        self._writers = {}
        self.timing = EvaluationTiming(
            physics_hz=1 / task.spec.physics_dt_s,
            policy_hz=task.obs_manager.collect_freq,
            camera_hz=task.obs_manager.collect_freq,
            render_interval=task.sim_config.render_interval,
            cadence="quantized" if task.obs_manager.quantized_control else "integral",
        )

    def __getattr__(self, name):
        return getattr(self.task, name)

    def reset(self, seed=None):
        self.task.reset(seed=seed)
        self.model_client.call(func_name="reset")
        self.end_flag, self.take_action_cnt = [False], [0]
        self.eval_result = {"eval_time": 0, "success_time": 0}
        self._outcome = None

    def observation(self):
        return self.task.observation()

    def get_obs(self):
        observation = self.task.observation()[0]
        if self.eval_cfg.get("record_video", False):
            from pathlib import Path

            from demo2eval.simulation.replay import VideoWriter

            directory = Path(self.save_dir)
            directory.mkdir(parents=True, exist_ok=True)
            for name, view in observation["vision"].items():
                frame = np.asarray(view["color"])
                if name not in self._writers:
                    self._writers[name] = VideoWriter(
                        directory / f"policy_{name}_episode.mp4",
                        tuple(frame.shape[1::-1]),
                        self.timing.policy_hz,
                    )
                self._writers[name].write(frame)
        return observation

    def is_episode_end(self):
        return self.end_flag[0]

    def take_action(self, action):
        expected, targets = set(), {}
        for robot, native in zip(
            self.task.spec.robots, self.task.robot_manager.robot_list, strict=True
        ):
            arm = self.task.robot_manager.process_name(native.arm_name)
            finger = self.task.robot_manager.process_name(native.gripper_name)
            expected.update((arm, finger))
            if arm not in action or finger not in action:
                raise ValueError("policy action omitted declared robot channels")
            q, g = np.asarray(action[arm], float), np.asarray(action[finger], float)
            if (
                q.shape != (len(robot.joints),)
                or g.shape != (1,)
                or not np.isfinite(q).all()
                or not np.isfinite(g).all()
                or not 0 <= g[0] <= 1
            ):
                raise ValueError("direct policy action violates declared joint/opening channels")
            targets[robot.name] = np.r_[q, g]
        if set(action) != expected:
            raise ValueError("policy action contains undeclared channels")
        self.task.apply_targets(targets)
        self.take_action_cnt[0] += 1
        for _ in range(self.timing.steps_for_action(self.take_action_cnt[0])):
            self.task.sim_step(render=False)
        self._outcome = self.task.evaluate()
        self.end_flag[0] = bool(self._outcome["terminated"] or self._outcome["truncated"])

    def run_eval(self):
        try:
            self.driver(self, self.model_client)
            self.eval_result = {
                "eval_time": int(self.is_episode_end()),
                "success_time": int(self._outcome["success"]),
            }
        finally:
            for writer in self._writers.values():
                writer.close()
            self._writers.clear()

    def save_video(self, *args):
        # Frames already stream to owned files during each policy observation.
        pass

    def close(self):
        self.task.close()
