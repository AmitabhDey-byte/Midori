from __future__ import annotations

import math
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from goal_navigation_env import DEFAULT_MODEL_PATH, MidoriGoalNavigationEnv, RL_COMMANDS, ROOT_STAND_HEIGHT_M
import gait


class MidoriWaveSkillEnv(MidoriGoalNavigationEnv):
    def __init__(self, model_path=None, render_mode=None, shared_world=None):
        super().__init__(model_path=model_path or DEFAULT_MODEL_PATH, render_mode=render_mode,
                         frame_skip=10, episode_seconds=8.0, shared_world=shared_world)
        self.action_repeat = 5
        self.max_episode_steps = int(8.0 / (self.model.opt.timestep * self.frame_skip * self.action_repeat))
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(52,), dtype=np.float32)
        self.wave_leg = "front_left"
        self.support_leg = "rear_right"
        self.wave_start_s = 2.0
        self.wave_frequency_hz = 0.65
        self.previous_action = np.zeros(2, dtype=np.float32)
        self.pose_targets = {}
        self.step_count = 0
        self.wave_started_at = 0.0

    def begin_wave(self):
        self.wave_started_at = float(self.data.time)
        self.previous_action[:] = 0.0
        self.step_count = 0
        for name in self.joint_names:
            angle = 0.0
            if name.endswith("hip_pitch"):
                angle = gait.REST_FEMUR_ANGLE
            elif name.endswith("knee_pitch"):
                angle = gait.REST_TIBIA_ANGLE
            self.pose_targets[name] = angle

    def _set_pose(self):
        self.begin_wave()
        for index, name in enumerate(self.joint_names):
            address = self.joint_qpos_addresses[index]
            self.data.qpos[address] = self.pose_targets[name]
            self.data.ctrl[self.actuator_ids[name]] = self.pose_targets[name]
        mujoco.mj_forward(self.model, self.data)
        self.last_foot_contacts = gait.foot_contact_flags(
            self.data, self.foot_geom_id_by_leg, self.floor_geom_id
        )

    def _reference(self, elapsed):
        if elapsed < self.wave_start_s:
            return 0.0, gait.REST_TIBIA_ANGLE, 0.0
        phase = 2.0 * math.pi * self.wave_frequency_hz * (elapsed - self.wave_start_s)
        yaw = math.radians(6.0) + math.radians(20.0) * math.sin(phase)
        knee = math.radians(30.0) + math.radians(12.0) * (0.5 + 0.5 * math.cos(phase))
        return yaw, knee, phase

    def _observation(self):
        base = super()._observation()[5:-5]
        elapsed = self.data.time - self.wave_started_at
        _, _, phase = self._reference(elapsed)
        active = float(elapsed >= self.wave_start_s)
        return np.concatenate((base, np.array([math.sin(phase), math.cos(phase), active], dtype=np.float32)))

    def reset(self, *, seed=None, options=None):
        observation, info = super().reset(
            seed=seed,
            options={"start_xy": (0.0, 0.0), "start_yaw": 0.0, "goal_xy": (0.6, 0.0)},
        )
        self._set_pose()
        self.previous_action[:] = 0.0
        self.step_count = 0
        observation = self._observation()
        info.update({"wave_leg": self.wave_leg, "diagonal_support_leg": self.support_leg})
        return observation, info

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError("Wave action must contain normalized coxa-yaw and knee targets")
        action = np.clip(action, -1.0, 1.0)
        yaw_target = float(action[0]) * math.radians(30.0)
        knee_target = float(np.clip(
            gait.REST_TIBIA_ANGLE + float(action[1]) * math.radians(30.0),
            self.joint_low[self.joint_names.index("front_left_knee_pitch")],
            self.joint_high[self.joint_names.index("front_left_knee_pitch")],
        ))
        elapsed = self.data.time - self.wave_started_at
        support_blend = min(1.0, max(0.0, elapsed / self.wave_start_s))
        self.pose_targets["rear_right_hip_pitch"] = (
            gait.REST_FEMUR_ANGLE
            + support_blend * (math.radians(-48.0) - gait.REST_FEMUR_ANGLE)
        )
        self.pose_targets["rear_right_knee_pitch"] = (
            gait.REST_TIBIA_ANGLE
            + support_blend * (math.radians(4.0) - gait.REST_TIBIA_ANGLE)
        )
        self.pose_targets["front_left_hip_abduction"] = yaw_target
        self.pose_targets["front_left_knee_pitch"] = knee_target
        targets = gait.bounded_targets(self.pose_targets, self.control_limits)
        for _ in range(self.action_repeat):
            for name, target in targets.items():
                self.data.ctrl[self.actuator_ids[name]] = target
            for _ in range(self.frame_skip):
                mujoco.mj_step(self.model, self.data)
            self.last_foot_contacts = gait.foot_contact_flags(
                self.data, self.foot_geom_id_by_leg, self.floor_geom_id
            )
        self.step_count += 1
        elapsed = self.data.time - self.wave_started_at
        yaw_reference, knee_reference, _ = self._reference(elapsed)
        contact = self._foot_contacts()
        support_score = float(contact[1] + contact[2] + contact[3]) / 3.0
        wave_contact_penalty = float(contact[0]) if elapsed >= self.wave_start_s else 0.0
        yaw_index = self.joint_names.index("front_left_hip_abduction")
        knee_index = self.joint_names.index("front_left_knee_pitch")
        yaw_actual = float(self.data.qpos[self.joint_qpos_addresses[yaw_index]])
        knee_actual = float(self.data.qpos[self.joint_qpos_addresses[knee_index]])
        yaw_error = (yaw_actual - yaw_reference) / math.radians(25.0)
        knee_error = (knee_actual - knee_reference) / math.radians(35.0)
        rotation = self._body_rotation()
        upright = float(np.clip(rotation[2, 2], -1.0, 1.0))
        height_error = abs(float(self.data.qpos[self.root_qpos_address + 2]) - ROOT_STAND_HEIGHT_M)
        smoothness = float(np.sum(np.square(action - self.previous_action)))
        reward = (
            1.0 - 0.8 * yaw_error * yaw_error - 0.7 * knee_error * knee_error
            + 0.6 * support_score + 0.5 * upright - 0.35 * wave_contact_penalty
            - 2.0 * height_error - 0.04 * smoothness
        )
        self.previous_action = action.copy()
        fallen = self._fallen()
        terminated = bool(fallen)
        truncated = self.step_count >= self.max_episode_steps and not terminated
        if fallen:
            reward -= 12.0
        elif truncated:
            reward += 8.0 * support_score + 4.0 * upright
        observation = self._observation()
        info = {
            "is_success": bool(truncated and not fallen and support_score > 0.5),
            "is_fallen": fallen,
            "support_contacts": int(contact[1] + contact[2] + contact[3]),
            "wave_foot_contact": bool(contact[0]),
            "root_height_m": float(self.data.qpos[self.root_qpos_address + 2]),
            "wave_yaw_target_rad": yaw_target,
            "wave_knee_target_rad": knee_target,
            "episode_seconds": elapsed,
        }
        if self.render_mode == "human":
            self.render()
        return observation, float(reward), terminated, truncated, info


class MidoriClimbSkillEnv(MidoriGoalNavigationEnv):
    CLEARANCE_OPTIONS_M = np.array([0.03, 0.04, 0.05, 0.07], dtype=np.float32)

    def __init__(self, model_path=None, render_mode=None, max_obstacle_height_m=0.055):
        super().__init__(model_path=model_path or DEFAULT_MODEL_PATH, render_mode=render_mode, frame_skip=10, episode_seconds=200.0)
        self.max_episode_steps = int(200.0 / (self.model.opt.timestep * self.frame_skip * self.action_repeat))
        self.action_space = spaces.Discrete(len(self.CLEARANCE_OPTIONS_M))
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(63,), dtype=np.float32)
        self.max_obstacle_height_m = float(max_obstacle_height_m)
        if not 0.015 <= self.max_obstacle_height_m <= 0.08:
            raise ValueError("Maximum obstacle height must be between 0.015 and 0.08 m")
        self.obstacle_geom_id = self._require_id(mujoco.mjtObj.mjOBJ_GEOM, "rl_climb_obstacle_geom")
        self.obstacle_body_id = self._require_id(mujoco.mjtObj.mjOBJ_BODY, "rl_climb_obstacle")
        self.obstacle_mocap_id = int(self.model.body_mocapid[self.obstacle_body_id])
        self.chassis_geom_id = self._require_id(mujoco.mjtObj.mjOBJ_GEOM, "chassis_geom")
        self.robot_collision_geoms = {self.chassis_geom_id, *self.foot_geom_ids}
        self.robot_collision_geoms.update(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{leg}_{part}")
            for leg in self.foot_names for part in ("hip_mount", "upper_geom", "lower_geom")
        )
        self.robot_collision_geoms.discard(-1)
        self.obstacle_x = 0.0
        self.obstacle_height = 0.03
        self.obstacle_half_length = 0.018
        self.current_clearance = float(self.CLEARANCE_OPTIONS_M[0])
        self.previous_x = -0.25
        self.step_count = 0
        self.tracked_barrier = None
        self.barrier_contact = False

    def _observation(self):
        base = super()._observation()
        delta_world = np.array([
            self.obstacle_x - self.data.qpos[self.root_qpos_address],
            -self.data.qpos[self.root_qpos_address + 1],
            0.0,
        ])
        relative = self._body_rotation().T @ delta_world
        extra = np.array([
            relative[0] / 1.5,
            relative[1] / 1.5,
            self.obstacle_height / 0.10,
            self.current_clearance / float(self.CLEARANCE_OPTIONS_M[-1]),
        ], dtype=np.float32)
        return np.concatenate((base, extra))

    def reset(self, *, seed=None, options=None):
        super().reset(
            seed=seed,
            options={"start_xy": (-0.25, 0.0), "start_yaw": 0.0, "goal_xy": (1.15, 0.0)},
        )
        options = options or {}
        self.obstacle_x = float(options.get("obstacle_x", self.np_random.uniform(0.52, 0.54)))
        self.obstacle_height = float(options.get(
            "obstacle_height_m", self.np_random.uniform(0.015, self.max_obstacle_height_m)
        ))
        if not 0.015 <= self.obstacle_height <= self.max_obstacle_height_m:
            raise ValueError("obstacle_height_m is outside the configured curriculum range")
        self.obstacle_half_length = float(self.np_random.uniform(0.015, 0.02))
        self.model.geom_size[self.obstacle_geom_id] = [
            self.obstacle_half_length, 1.25, self.obstacle_height / 2.0
        ]
        self.data.mocap_pos[self.obstacle_mocap_id] = [
            self.obstacle_x, 0.0, self.obstacle_height / 2.0
        ]
        self.current_clearance = float(self.CLEARANCE_OPTIONS_M[0])
        self.tracked_barrier = None
        self.barrier_contact = False
        self.crossed_feet = set()
        self.stuck_steps = 0
        self.recovery_remaining = 0
        self.recovery_cooldown = 0
        self.recovery_leg = None
        self.recovery_targets = {}
        self.recovery_count = 0
        self.recovery_attempts = {"rear_left": 0, "rear_right": 0}
        self.recovery_crawl_steps = 0
        self.recovery_start_foot = None
        self.recovery_target_x = 0.0
        self.recovery_elapsed = 0.0
        self.previous_x = float(self.data.qpos[self.root_qpos_address])
        self.step_count = 0
        mujoco.mj_forward(self.model, self.data)
        observation = self._observation()
        info = {
            "obstacle_x_m": self.obstacle_x,
            "obstacle_height_m": self.obstacle_height,
            "obstacle_length_m": self.obstacle_half_length * 2.0,
        }
        return observation, info

    def step(self, action):
        if isinstance(action, bool) or not self.action_space.contains(action) or int(action) >= len(self.CLEARANCE_OPTIONS_M):
            raise ValueError("Unknown foot-clearance option")
        clearance_index = int(action)
        command = "forward"
        self.current_clearance = float(self.CLEARANCE_OPTIONS_M[clearance_index])
        self._select_command(command)
        recovering = self.recovery_remaining > 0
        recovery_crawl = self.recovery_crawl_steps > 0 and not recovering
        chassis_collision = False
        for _ in range(self.action_repeat):
            targets = dict(self.recovery_targets) if recovering else self._joint_targets(
                max(self.current_clearance, 0.11) if recovery_crawl else self.current_clearance,
                0.18 if recovery_crawl else 0.10,
            )
            if recovering:
                phase = min(1.0, self.recovery_elapsed / 1.0)
                targets.update(self._rear_foot_reposition_targets(phase))
            self.last_targets = gait.bounded_targets(targets, self.control_limits)
            for name, target in self.last_targets.items():
                self.data.ctrl[self.actuator_ids[name]] = target
            for _ in range(self.frame_skip):
                mujoco.mj_step(self.model, self.data)
                # A collision that ends before the next PPO decision still
                # matters. Latch both contacts over all physics substeps.
                if not chassis_collision or (self.tracked_barrier is not None and not self.barrier_contact):
                    for index in range(self.data.ncon):
                        contact = self.data.contact[index]
                        if ((contact.geom1 == self.obstacle_geom_id and contact.geom2 == self.chassis_geom_id)
                                or (contact.geom2 == self.obstacle_geom_id and contact.geom1 == self.chassis_geom_id)):
                            chassis_collision = True
                        if ((contact.geom1 == self.tracked_barrier and contact.geom2 in self.robot_collision_geoms)
                                or (contact.geom2 == self.tracked_barrier and contact.geom1 in self.robot_collision_geoms)):
                            self.barrier_contact = True
            if recovering:
                self.recovery_elapsed += self.frame_skip * self.model.opt.timestep
            self.last_foot_contacts = gait.foot_contact_flags(
                self.data, self.foot_geom_id_by_leg, self.floor_geom_id
            )
        if recovering:
            self.recovery_remaining -= 1
            if self.recovery_remaining == 0:
                self.recovery_cooldown = 12
                self.recovery_crawl_steps = 20
        elif recovery_crawl:
            self.recovery_crawl_steps -= 1
        self.step_count += 1
        root_x = float(self.data.qpos[self.root_qpos_address])
        progress = root_x - self.previous_x
        self.previous_x = root_x
        if self.recovery_cooldown > 0 and not recovering:
            self.recovery_cooldown -= 1
        fallen = self._fallen()
        out_of_bounds = self._out_of_bounds()
        obstacle_far_edge = self.obstacle_x + self.obstacle_half_length
        crossed_now = {
            index for index, geom_id in enumerate(self.foot_geom_ids)
            if float(self.data.geom_xpos[geom_id][0]) >= obstacle_far_edge + 0.015
        }
        newly_crossed = crossed_now - self.crossed_feet
        self.crossed_feet.update(crossed_now)
        stalled_at_edge = 1 < len(crossed_now) < len(self.foot_geom_ids) and not newly_crossed
        near_obstacle = abs(self.obstacle_x - root_x) < 0.30
        if not recovering and self.recovery_cooldown == 0:
            stalled = near_obstacle and (progress < 0.0002 or stalled_at_edge)
            self.stuck_steps = self.stuck_steps + 1 if stalled else 0
            if self.stuck_steps >= 20:
                rear_candidates = [
                    leg for leg in ("rear_left", "rear_right")
                    if float(self.data.geom_xpos[self.foot_geom_id_by_leg[leg]][0]) < obstacle_far_edge + 0.015
                    and self.recovery_attempts[leg] < 3
                ]
                if rear_candidates:
                    self.recovery_leg = min(
                        rear_candidates,
                        key=lambda leg: (
                            self.recovery_attempts[leg],
                            -float(self.data.geom_xpos[self.foot_geom_id_by_leg[leg]][0]),
                        ),
                    )
                    self.recovery_targets = dict(self.last_targets)
                    foot_geom_id = self.foot_geom_id_by_leg[self.recovery_leg]
                    self.recovery_start_foot = self.data.geom_xpos[foot_geom_id].copy()
                    self.recovery_target_x = obstacle_far_edge + 0.03
                    self.recovery_elapsed = 0.0
                    self.recovery_remaining = 5
                    self.recovery_count += 1
                    self.recovery_attempts[self.recovery_leg] += 1
                self.stuck_steps = 0
        success = len(crossed_now) == len(self.foot_geom_ids) and not fallen
        terminated = bool(success or fallen or out_of_bounds)
        truncated = self.step_count >= self.max_episode_steps and not terminated
        reward = 18.0 * progress + 0.75 * len(newly_crossed) - 0.02 - (0.1 if chassis_collision else 0.0)
        if success:
            reward += 25.0
        elif fallen:
            reward -= 25.0
        elif out_of_bounds:
            reward -= 10.0
        observation = self._observation()
        info = {
            "is_success": success,
            "is_fallen": fallen,
            "out_of_bounds": out_of_bounds,
            "chassis_obstacle_collision": chassis_collision,
            "root_x_m": root_x,
            "obstacle_x_m": self.obstacle_x,
            "obstacle_height_m": self.obstacle_height,
            "foot_clearance_m": self.current_clearance,
            "feet_past_obstacle": len(crossed_now),
            "rear_foot_recovery": recovering,
            "recovery_crawl": recovery_crawl,
            "recovery_leg": self.recovery_leg if recovering else None,
            "recovery_count": self.recovery_count,
            "command": command,
            "episode_seconds": self.step_count * self.action_repeat * self.frame_skip * self.model.opt.timestep,
        }
        if self.render_mode == "human":
            self.render()
        return observation, float(reward), terminated, truncated, info

    def _rear_foot_reposition_targets(self, phase):
        start = self.recovery_start_foot
        blend = gait.smoothstep01(phase)
        foot_world = np.array([
            start[0] + blend * (self.recovery_target_x - start[0]),
            start[1],
            max(start[2], gait.FOOT_RADIUS)
            + max(self.obstacle_height + 0.025, 0.04) * math.sin(math.pi * phase),
        ])
        root_world = self.data.xpos[self.chassis_body_id]
        foot_body = self._body_rotation().T @ (foot_world - root_world)
        hip_x, hip_y, heading, _ = gait.LEG_INFO[self.recovery_leg]
        relative_x = float(foot_body[0]) - hip_x
        relative_y = float(foot_body[1]) - hip_y
        local_x = math.cos(heading) * relative_x + math.sin(heading) * relative_y
        local_y = -math.sin(heading) * relative_x + math.cos(heading) * relative_y
        yaw, femur, tibia = gait.inverse_kinematics(local_x, local_y, -float(foot_body[2]))
        targets = {
            f"{self.recovery_leg}_hip_abduction": yaw,
            f"{self.recovery_leg}_hip_pitch": femur,
            f"{self.recovery_leg}_knee_pitch": tibia,
        }
        for name, target in targets.items():
            index = self.joint_names.index(name)
            targets[name] = float(np.clip(target, self.joint_low[index], self.joint_high[index]))
        return targets
