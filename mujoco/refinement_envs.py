import math

import mujoco
import numpy as np

from goal_navigation_env import MidoriGoalNavigationEnv
from skill_envs import MidoriClimbSkillEnv, MidoriWaveSkillEnv


VERSION = "stable_completion_v1"
CLIMB_VERSION = "stable_completion_v2"
WAVE_VERSION = "bounded_gesture_v2"


class RefinedClimbEnv(MidoriClimbSkillEnv):
    reward_version = CLIMB_VERSION

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Include the hip mounts along with the chassis, leg capsules and toes.
        self.robot_geoms = sorted(self.robot_collision_geoms)
        self.original_friction = self.model.geom_friction.copy()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.model.geom_friction[:] = self.original_friction
        self.model.geom_friction[:, 0] *= self.np_random.uniform(0.9, 1.1)
        self.obstacle_half_length = float(self.np_random.uniform(0.015, 0.025))
        self.model.geom_size[self.obstacle_geom_id, 0] = self.obstacle_half_length
        mujoco.mj_forward(self.model, self.data)
        self.landed_feet = set()
        self.rewarded_feet = set()
        self.stable_steps = 0
        self.last_clearance = self.current_clearance
        self.last_recoveries = 0
        self.max_progress_x = float(self.data.qpos[self.root_qpos_address])
        self.initial_x = self.max_progress_x
        self.ever_geometric_success = False
        return self._observation(), {"reward_version": self.reward_version,
            "obstacle_height_m": self.obstacle_height, "obstacle_length_m": 2 * self.obstacle_half_length}

    def _fully_clear(self, edge):
        for geom in self.robot_geoms:
            center = self.data.geom_xpos[geom, 0]
            rotation = self.data.geom_xmat[geom].reshape(3, 3)
            size = self.model.geom_size[geom]
            kind = self.model.geom_type[geom]
            if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                extent = abs(rotation[0, 2]) * size[1] + size[0]
            elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                extent = float(np.abs(rotation[0]) @ size)
            else:
                extent = size[0]
            if center - extent <= edge + 0.005:
                return False
        return True

    def step(self, action):
        observation, _, _, _, info = super().step(action)
        self.ever_geometric_success |= bool(info["is_success"])
        x = float(self.data.qpos[self.root_qpos_address])
        y = float(self.data.qpos[self.root_qpos_address + 1])
        edge = self.obstacle_x + self.obstacle_half_length
        contacts = self._foot_contacts()
        crossed = {i for i, geom in enumerate(self.foot_geom_ids)
                   if self.data.geom_xpos[geom, 0] > edge + 0.015}
        landed = {i for i in crossed if contacts[i] > 0.5}
        self.landed_feet.intersection_update(crossed)
        self.landed_feet.update(landed)
        new_landed = landed - self.rewarded_feet
        self.rewarded_feet.update(landed)
        upright = float(self._body_rotation()[2, 2])
        body_speed = float(np.linalg.norm(self.data.qvel[self.root_dof_address + 3:self.root_dof_address + 6]))
        failed = bool(info["is_fallen"] or info["out_of_bounds"] or abs(y) > 0.50)
        stable = (not failed and not info["chassis_obstacle_collision"]
                  and not info["rear_foot_recovery"] and len(self.landed_feet) == 4
                  and contacts.sum() >= 2 and upright >= 0.85 and body_speed < 2.5
                  and self._fully_clear(edge))
        self.stable_steps = self.stable_steps + 1 if stable else 0
        success = self.stable_steps >= 5
        progress = max(0.0, min(x, edge + 0.30) - self.max_progress_x)
        self.max_progress_x = max(self.max_progress_x, min(x, edge + 0.30))
        parts = {
            "progress": 10.0 * progress,
            "landed_foot": 0.5 * len(new_landed),
            "time": -0.02,
            "tilt": -0.08 * max(0.0, 0.9 - upright),
            "lateral": -0.03 * min(abs(y) / 0.3, 2.0),
            "collision": -0.15 * float(info["chassis_obstacle_collision"]),
            "recovery": -0.10 * (self.recovery_count - self.last_recoveries),
            "switch": -0.005 * float(self.current_clearance != self.last_clearance),
            "terminal": 40.0 if success else -25.0 if failed else 0.0,
        }
        terminated = success or failed
        truncated = self.step_count >= self.max_episode_steps and not terminated
        if truncated:
            parts["terminal"] = -5.0
        self.last_clearance = self.current_clearance
        self.last_recoveries = self.recovery_count
        info.update(is_success=success, stable_steps=self.stable_steps,
                    landed_feet=len(self.landed_feet), reward_terms=parts,
                    geometric_success_seen=self.ever_geometric_success,
                    reward_version=self.reward_version, corridor_exit=abs(y) > 0.50)
        return observation, float(sum(parts.values())), terminated, truncated, info


class RefinedWaveEnv(MidoriWaveSkillEnv):
    reward_version = WAVE_VERSION
    GESTURE_CREDIT = 10.0
    TERMINAL_REWARD = 25.0

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.original_friction = self.model.geom_friction.copy()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.model.geom_friction[:] = self.original_friction
        self.model.geom_friction[:, 0] *= self.np_random.uniform(0.9, 1.1)
        return self._observation(), {"reward_version": self.reward_version}

    def begin_wave(self):
        super().begin_wave()
        self.wave_errors = []
        self.wave_yaws = []
        self.airborne_samples = 0
        self.support_samples = 0
        self.gesture_finished = False

    def _reference(self, elapsed):
        yaw, knee, phase = super()._reference(elapsed)
        return yaw, max(knee, 1.10 - math.radians(30.0)), phase

    def step(self, action):
        if self.gesture_finished:
            raise RuntimeError("Begin a new wave before stepping a completed gesture")
        previous_action = self.previous_action.copy()
        obs, _, terminated, truncated, info = super().step(action)
        elapsed = self.data.time - self.wave_started_at
        active = elapsed >= self.wave_start_s
        tracking = 0.0
        if active:
            yaw_ref, knee_ref, _ = self._reference(elapsed)
            actual = [float(self.data.qpos[self.joint_qpos_addresses[self.joint_names.index(name)]])
                      for name in ("front_left_hip_abduction", "front_left_knee_pitch")]
            sample_error = np.degrees(np.abs(np.array(actual) - [yaw_ref, knee_ref]))
            self.wave_errors.append(sample_error)
            self.wave_yaws.append(math.degrees(actual[0]))
            self.airborne_samples += not info["wave_foot_contact"]
            self.support_samples += info["support_contacts"] >= 2
            # Only credit a supported, airborne gesture that tracks its
            # reference. Across the whole episode this can pay at most 10.
            if not info["wave_foot_contact"] and info["support_contacts"] >= 2:
                quality = max(0.0, 1.0 - max(sample_error / np.array([25.0, 35.0])))
                tracking = (self.GESTURE_CREDIT / self.max_episode_steps) * quality
        count = max(1, len(self.wave_errors))
        errors = np.mean(self.wave_errors, axis=0) if self.wave_errors else np.array([180., 180.])
        amplitude = float(np.ptp(self.wave_yaws)) if self.wave_yaws else 0.0
        airborne = self.airborne_samples / count
        supported = self.support_samples / count
        outside = self._out_of_bounds()
        upright = float(self._body_rotation()[2, 2])
        failed = bool(terminated or info["is_fallen"] or outside)
        # Eight seconds is the task horizon. Evaluate the gesture and terminate
        # the MDP here, so PPO cannot bootstrap past its final score.
        success = bool(truncated and not failed and max(errors) <= 8.0
                       and amplitude >= 25.0 and airborne >= 0.8 and supported >= 0.9
                       and upright >= 0.85 and info["support_contacts"] >= 2)
        self.gesture_finished = bool(failed or truncated)
        parts = {
            "tracking": float(tracking),
            "support": -0.05 * max(0, 2 - info["support_contacts"]),
            "tilt": -0.08 * max(0.0, 0.9 - upright),
            "contact": -0.15 * float(active and info["wave_foot_contact"]),
            "smoothness": -0.01 * float(np.square(self.previous_action - previous_action).sum()),
            "terminal": (self.TERMINAL_REWARD if success else -self.TERMINAL_REWARD)
                        if self.gesture_finished else 0.0,
        }
        info.update(is_success=success, yaw_mae_deg=float(errors[0]), knee_mae_deg=float(errors[1]),
                    wave_amplitude_deg=amplitude, airborne_fraction=airborne,
                    supported_fraction=supported, out_of_bounds=outside,
                    gesture_finished=self.gesture_finished, reward_terms=parts,
                    reward_version=self.reward_version)
        return obs, float(sum(parts.values())), self.gesture_finished, False, info


class RefinedNavigationEnv(MidoriGoalNavigationEnv):
    reward_version = VERSION

    def set_goal(self, point):
        """Start a new goal without teleporting the robot or resetting its gait."""
        self.goal_xy[:] = point
        self.data.mocap_pos[self.goal_mocap_id] = [*self.goal_xy, 0.0]
        mujoco.mj_forward(self.model, self.data)
        self.previous_distance = self._distance_to_goal()
        self.goal_contact_steps = 0
        self.goal_contact_seen = False
        self.step_count = 0
        return self._observation()

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.goal_contact_steps = 0
        self.goal_contact_seen = False
        return obs, info

    def step(self, action):
        previous_distance = self._distance_to_goal()
        previous_command = self.current_command
        obs, _, _, _, info = super().step(action)
        distance = self._distance_to_goal()
        contacts = self._foot_contacts()
        touching = any(contacts[i] > 0.5 and np.linalg.norm(self.data.geom_xpos[g][:2] - self.goal_xy) <= 0.06
                       for i, g in enumerate(self.foot_geom_ids))
        # Leaving the goal area invalidates an earlier touch. A return to the
        # vicinity without grounding a foot on the target cannot finish a task.
        self.goal_contact_seen = touching or (self.goal_contact_seen and distance < 0.23)
        stable = self.goal_contact_seen and distance < 0.23 and contacts.sum() >= 2 and self._body_rotation()[2, 2] >= 0.85
        self.goal_contact_steps = self.goal_contact_steps + 1 if stable else 0
        failed = bool(info["is_fallen"] or info["out_of_bounds"])
        success = self.goal_contact_steps >= 3 and not failed
        parts = {"progress": 4.0 * (previous_distance - distance), "time": -0.01,
                 "switch": -0.005 * float(previous_command != self.current_command),
                 "terminal": 25.0 if success else -25.0 if info["is_fallen"] else -10.0 if info["out_of_bounds"] else 0.0}
        terminated = success or failed
        truncated = self.step_count >= self.max_episode_steps and not terminated
        if truncated:
            parts["terminal"] = -3.0
        info.update(is_success=success, stable_steps=self.goal_contact_steps,
                    reward_terms=parts, reward_version=VERSION)
        return obs, float(sum(parts.values())), terminated, truncated, info


def make_refined_env(skill, height=0.03, render_mode=None):
    if skill in ("terrain", "course"):
        from terrain_env import MidoriTerrainEnv
        return MidoriTerrainEnv(max_obstacle_height_m=height, render_mode=render_mode, course=skill == "course")
    if skill == "climb":
        return RefinedClimbEnv(max_obstacle_height_m=height, render_mode=render_mode)
    if skill == "wave":
        return RefinedWaveEnv(render_mode=render_mode)
    if skill == "navigation":
        return RefinedNavigationEnv(render_mode=render_mode)
    raise ValueError(f"Unknown skill: {skill}")
