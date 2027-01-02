import copy
import math
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from gymnasium import spaces

from goal_navigation_env import DEFAULT_MODEL_PATH
from refinement_envs import RefinedClimbEnv


VERSION = "obstacle_course_steering_v3"
FRONT_STALL_STEPS = 30  # Six seconds at the course policy's 5 Hz decision rate.
FRONT_CRAWL_STEPS = 12  # Two full gait cycles with the existing recovery stride.
FRONT_ATTEMPTS_PER_BARRIER = 3


class MidoriTerrainEnv(RefinedClimbEnv):
    reward_version = VERSION

    def __init__(self, max_obstacle_height_m=0.04, render_mode=None, course=False, front_recovery=False):
        self.course = course
        self.front_recovery = front_recovery
        tree = ET.parse(DEFAULT_MODEL_PATH)
        root = tree.getroot()
        for asset in root.findall(".//*[@file]"):
            asset.set("file", str((DEFAULT_MODEL_PATH.parent / asset.get("file")).resolve()))
        world = root.find("worldbody")
        obstacle = world.find("body[@name='rl_climb_obstacle']")
        for i in (1, 2):
            extra = copy.deepcopy(obstacle)
            extra.set("name", f"course_obstacle_{i}")
            extra.find("geom").set("name", f"course_obstacle_geom_{i}")
            extra.find("geom").set("rgba", "0.2 0.5 0.65 1" if i == 1 else "0.6 0.4 0.7 1")
            world.append(extra)
        world.find("geom[@name='floor']").set("size", "5 2 0.1")
        for geom in list(world.findall("geom")):
            if geom.get("name", "").startswith("arena_border"):
                world.remove(geom)
        with tempfile.TemporaryDirectory(prefix="midori_terrain_") as folder:
            path = Path(folder) / "terrain.xml"
            tree.write(path, encoding="utf-8")
            super().__init__(model_path=path, render_mode=render_mode,
                             max_obstacle_height_m=max_obstacle_height_m)
        self.course_geoms = [self.obstacle_geom_id] + [
            self._require_id(mujoco.mjtObj.mjOBJ_GEOM, f"course_obstacle_geom_{i}") for i in (1, 2)]
        self.course_bodies = [self.obstacle_body_id] + [
            self._require_id(mujoco.mjtObj.mjOBJ_BODY, f"course_obstacle_{i}") for i in (1, 2)]
        self.course_mocaps = [int(self.model.body_mocapid[b]) for b in self.course_bodies]
        self.layout = []
        self.obstacle_index = 0
        self.completed_obstacles = 0
        self.total_recoveries = 0
        self.segment_start = 0
        self.course_command = "forward"
        self.episode_finished = False
        if self.course:
            self.action_space = spaces.Discrete(12)

    def _select_command(self, command):
        super()._select_command(self.course_command if self.course else command)

    def _out_of_bounds(self):
        x, y = self.data.qpos[self.root_qpos_address:self.root_qpos_address + 2]
        end = self.layout[-1][0] + 0.85 if self.layout else 4.5
        return bool(x < -0.8 or x > end or abs(y) > 0.5)

    def render(self):
        opening = self.viewer is None
        super().render()
        if opening and self.viewer is not None:
            self.viewer.cam.lookat[:] = [1.25, 0.0, 0.08]
            self.viewer.cam.distance = 4.6
            self.viewer.cam.azimuth = 100
            self.viewer.cam.elevation = -40

    def _activate(self, index):
        self.obstacle_index = index
        self.obstacle_geom_id = self.course_geoms[index]
        self.obstacle_body_id = self.course_bodies[index]
        self.obstacle_mocap_id = self.course_mocaps[index]
        self.obstacle_x, self.obstacle_height, self.obstacle_half_length = self.layout[index]
        self.goal_xy[:] = [self.obstacle_x + 0.62, 0.0]
        self.data.mocap_pos[self.goal_mocap_id] = [*self.goal_xy, 0.0]
        self.landed_feet.clear()
        self.rewarded_feet.clear()
        self.crossed_feet.clear()
        self.stable_steps = 0
        self.stuck_steps = 0
        self.recovery_remaining = 0
        self.recovery_cooldown = 0
        self.recovery_crawl_steps = 0
        self.recovery_count = 0
        self.last_recoveries = 0
        self.recovery_attempts = {"rear_left": 0, "rear_right": 0}
        self.ever_geometric_success = False
        self.max_progress_x = float(self.data.qpos[self.root_qpos_address])
        self.previous_x = self.max_progress_x
        self.segment_start = self.step_count
        self.front_attempts = 0
        self.front_crawl = False
        self.front_progress_x = self.previous_x
        self.last_front_progress_step = self.step_count
        mujoco.mj_forward(self.model, self.data)

    def reset(self, *, seed=None, options=None):
        self.obstacle_geom_id = self.course_geoms[0]
        self.obstacle_body_id = self.course_bodies[0]
        self.obstacle_mocap_id = self.course_mocaps[0]
        super().reset(seed=seed)
        options = options or {}
        # Draw the count even when pinned so the other terrain properties for
        # this seed stay unchanged in paired evaluation runs.
        drawn_count = self.np_random.choice([1, 2, 3], p=[0.25, 0.4, 0.35]) if self.course else 1
        count = options.get("obstacles", drawn_count)
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or not 1 <= count <= 3:
            raise ValueError("obstacles must be 1, 2 or 3")
        count = int(count)
        first_height = options.get("first_barrier_height_m")
        if first_height is not None:
            first_height = float(first_height)
            if not 0.015 <= first_height <= 0.125:
                raise ValueError("first_barrier_height_m must be between 0.015 and 0.125 m")
        self.model.geom_friction[:] = self.original_friction
        self.friction_scale = float(self.np_random.uniform(0.75, 1.2))
        self.model.geom_friction[:, 0] *= self.friction_scale
        x = float(self.np_random.uniform(0.40, 0.62))
        self.layout = []
        for i, (geom, mocap) in enumerate(zip(self.course_geoms, self.course_mocaps)):
            if i >= count:
                self.data.mocap_pos[mocap] = [0, 0, 5]
                continue
            height = float(self.np_random.uniform(0.015, self.max_obstacle_height_m))
            if i == 0 and first_height is not None:
                height = first_height
            half_length = float(self.np_random.uniform(0.015, 0.035 if self.course else 0.030))
            self.layout.append((x, height, half_length))
            self.model.geom_size[geom] = [half_length, 1.25, height / 2]
            self.data.mocap_pos[mocap] = [x, 0, height / 2]
            x += float(self.np_random.uniform(0.75, 1.05))
        qadr = self.root_qpos_address
        self.data.qpos[qadr:qadr + 2] += self.np_random.uniform([-0.04, -0.025], [0.04, 0.025])
        yaw = float(self.np_random.uniform(-math.radians(1), math.radians(1)))
        self.data.qpos[qadr + 3:qadr + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        self.max_episode_steps = 600 * count
        self.completed_obstacles = 0
        self.total_recoveries = 0
        self.front_recoveries = 0
        self.course_command = "forward"
        self.episode_finished = False
        self._activate(0)
        return self._observation(), {"reward_version": VERSION, "layout": self.layout,
                                    "friction_scale": self.friction_scale, "obstacles": count}

    def _recover_front(self):
        """Try a bounded high-step crawl when blocked before the low barrier.

        Individual steps oscillate with the gait. Measure net progress against
        a high-water mark, and leave any rear-foot placement to its own logic.
        """
        x, y = self.data.qpos[self.root_qpos_address:self.root_qpos_address + 2]
        if x >= self.front_progress_x + 0.02:
            self.front_progress_x = float(x)
            self.last_front_progress_step = self.step_count
        if self.recovery_remaining:
            self.front_crawl = False
            return False
        if self.recovery_crawl_steps:
            return self.front_crawl
        self.front_crawl = False
        rotation = self._body_rotation()
        if (self.step_count - self.last_front_progress_step >= FRONT_STALL_STEPS
                and self.front_attempts < FRONT_ATTEMPTS_PER_BARRIER
                and self.obstacle_height <= 0.025 and 0 < self.obstacle_x - x < 0.30
                and abs(y) < 0.39 and rotation[0, 0] >= 0.88 and rotation[2, 2] >= 0.90):
            self.front_attempts += 1
            self.front_recoveries += 1
            self.last_front_progress_step = self.step_count
            self.front_crawl = True
            self.recovery_crawl_steps = FRONT_CRAWL_STEPS
        return self.front_crawl

    def step(self, action):
        if self.episode_finished:
            raise RuntimeError("Reset the course before stepping a completed episode")
        if isinstance(action, bool) or not self.action_space.contains(action):
            raise ValueError("Unknown terrain action")
        action = int(action)
        previous_command = self.current_command
        front_crawl = self.course and self.front_recovery and self._recover_front()
        if self.course:
            if front_crawl:
                action = len(self.CLEARANCE_OPTIONS_M) - 1  # Forward, maximum clearance.
            self.course_command = ("forward", "left", "right")[action // 4]
        obs, reward, terminated, truncated, info = super().step(action % 4)
        switch_cost = -0.005 * float(self.course and previous_command != self.current_command)
        reward += switch_cost
        info["reward_terms"]["command_switch"] = switch_cost
        segment_success = bool(info["is_success"])
        if segment_success:
            self.completed_obstacles += 1
            self.total_recoveries += self.recovery_count
            if self.completed_obstacles < len(self.layout):
                reward -= 28.0
                info["reward_terms"]["terminal"] = 12.0
                self._activate(self.obstacle_index + 1)
                obs = self._observation()
                terminated = False
        success = self.completed_obstacles == len(self.layout)
        if not terminated and self.step_count - self.segment_start >= 600 and not truncated:
            truncated = True
            reward -= 5.0
            info["reward_terms"]["terminal"] = -5.0
        info.update(is_success=success, segment_success=segment_success,
                    command=self.current_command,
                    completed_obstacles=self.completed_obstacles, obstacles=len(self.layout),
                    course_fraction=self.completed_obstacles / len(self.layout),
                    active_obstacle=self.obstacle_index, friction_scale=self.friction_scale,
                    front_recoveries=self.front_recoveries, front_recovery=front_crawl,
                    total_recoveries=self.total_recoveries + (0 if success else self.recovery_count),
                    reward_version=VERSION)
        self.episode_finished = bool(terminated or truncated)
        return obs, reward, terminated, truncated, info
