import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from .arena import Arena, STOP_MARGIN
from .intents import GOALS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mujoco"))
from camera import RobotCamera
from goal_navigation_env import DEFAULT_MODEL_PATH, RL_COMMANDS
from refinement_envs import make_refined_env, RefinedNavigationEnv, RefinedWaveEnv


POLICIES = {
    "navigation": ROOT / "training/refinement_20261128/navigation/best_model.zip",
    "wave": ROOT / "training/refinement_20261128/wave/best_model.zip",
    "course": ROOT / "training/terrain_curriculum_20261128/course_low/best_model.zip",
}


class Simulation:
    def __init__(self, scene, headless, seed, checkpoints, obstacles=None, course_vision=None,
                 height=0.025, arena=None, front_recovery=False):
        if scene not in ("arena", "course") or (scene == "course" and arena is not None):
            raise ValueError("Choose arena or course. Maps require the arena scene.")
        if scene == "arena" and (obstacles is not None or course_vision is not None or front_recovery):
            raise ValueError("Course options require the course scene")
        self.scene = scene
        self.arena = arena or Arena(GOALS)
        self.seed = seed
        self.obstacles = obstacles
        self.checkpoints = checkpoints
        self.models = {}
        skill = "navigation" if scene == "arena" else "course"
        render_mode = None if headless else "human"
        if self.arena.walls:
            self.env = RefinedNavigationEnv(shared_world=self.arena.world(DEFAULT_MODEL_PATH),
                                            render_mode=render_mode)
        elif course_vision is None:
            self.env = make_refined_env(skill, height, render_mode)
        else:
            from .camera_course import CameraCourseEnv

            self.env = CameraCourseEnv(course_vision, max_obstacle_height_m=height, render_mode=render_mode)
        if scene == "course":
            self.env.front_recovery = front_recovery
        self.wave = RefinedWaveEnv(shared_world=(self.env.model, self.env.data)) if scene == "arena" else None
        self.camera = None
        try:
            self.reset()
        except Exception:
            self.close()
            raise

    def reset(self):
        self.active = None
        self.requires_reset = True
        self.route = []
        options = None
        if self.scene == "arena":
            options = {"start_xy": (0, 0), "start_yaw": 0, "goal_xy": next(iter(self.arena.goals.values()))}
        if self.obstacles is not None:
            options = {"obstacles": self.obstacles}
        self.observation, _ = self.env.reset(seed=self.seed, options=options)
        self.requires_reset = False

    @property
    def position(self):
        adr = self.env.root_qpos_address
        return tuple(float(x) for x in self.env.data.qpos[adr:adr + 2])

    def _check_state(self):
        if not all(np.isfinite(a).all() for a in (self.observation, self.env.data.qpos, self.env.data.qvel)):
            raise RuntimeError("Non-finite simulator state")
        if any(wall.distance(self.position) <= STOP_MARGIN for wall in self.arena.walls):
            raise RuntimeError("Wall clearance limit reached")

    def _policy(self, skill, env):
        if skill not in self.models:
            path = self.checkpoints[skill]
            if not path.is_file():
                raise FileNotFoundError(f"Missing {skill} checkpoint: {path}")
            policy = PPO.load(path, device="cpu")
            if policy.observation_space != env.observation_space or policy.action_space != env.action_space:
                raise ValueError(f"{skill} checkpoint has incompatible observation or action spaces")
            self.models[skill] = policy
        return self.models[skill]

    def start(self, intent):
        self.stop()
        if self.requires_reset:
            raise ValueError("Type reset to restart the scene before moving again")
        self._check_state()
        if intent == "cross":
            if self.scene != "course":
                raise ValueError("Use the course scene to cross obstacles")
            self._policy("course", self.env)
        else:
            if self.scene != "arena":
                raise ValueError("This command is available in the arena scene")
            if self.env._fallen() or self.env._out_of_bounds():
                raise ValueError("The robot needs an explicit reset before moving again")
            self.env._select_command("stop")
            self.env.step_count = 0
            if intent in {f"go_{key}" for key in self.arena.goals}:
                self.route = self.arena.plan(self.position, self.arena.goals[intent[-1]])
                self._policy("navigation", self.env)
                self.observation = self.env.set_goal(self.route[0])
            elif intent == "wave":
                self._policy("wave", self.wave)
                self.settle_steps = 5
            elif intent not in RL_COMMANDS[1:]:
                raise ValueError("Unknown motion or checkpoint missing from the map")
        self.started_at = float(self.env.data.time)
        self.active = intent

    def stop(self):
        self.active = None
        self.route = []

    def capture(self):
        if hasattr(self.env, "capture"):
            return self.env.capture()
        if self.camera is None:
            self.camera = RobotCamera(self.env.model)
        return self.camera.capture(self.env.data)

    def step(self):
        if self.active is None:
            raise RuntimeError("No active skill")
        try:
            self._check_state()
            result = self._advance()
            self._check_state()
            return result
        except Exception:
            self.stop()
            self.requires_reset = True
            raise

    def _advance(self):
        intent = self.active
        env = self.env
        if intent == "wave" and not self.settle_steps:
            env = self.wave
            action, _ = self.models["wave"].predict(self.observation, deterministic=True)
        elif intent == "wave":
            action = 0
        elif intent == "cross" or intent.startswith("go_"):
            policy = self.models["course" if intent == "cross" else "navigation"]
            action, _ = policy.predict(self.observation, deterministic=True)
        else:
            action = RL_COMMANDS.index(intent)
        if not env.action_space.contains(action):
            raise ValueError("Invalid skill action")
        self.observation, reward, terminated, truncated, info = env.step(action)
        if env is self.wave and self.env.viewer is not None:
            self.env.render()
        done = terminated or truncated
        if intent.startswith("go_") and len(self.route) > 1:
            # Intermediate corners are steering targets only. Switch as soon
            # as the actual pose has a clear next leg, without stopping gait.
            if (not info["is_fallen"] and not info["out_of_bounds"]
                    and info["goal_distance_m"] < 0.23 and self.arena.clear(self.position, self.route[1])):
                info["waypoint"] = self.route.pop(0)
                self.observation = self.env.set_goal(self.route[0])
                done = False
            elif info["is_success"]:
                raise RuntimeError("No clear exit from waypoint")
            info["is_success"] = False
        elif intent == "wave" and env is self.env:
            done = bool(info["is_fallen"] or info["out_of_bounds"])
            info["is_success"] = False
            self.settle_steps -= 1
            if self.settle_steps == 0 and not done:
                self.wave.begin_wave()
                self.observation = self.wave._observation()
        elif intent in RL_COMMANDS:
            failed = bool(info["is_fallen"] or info["out_of_bounds"])
            done = failed or env.step_count >= 15
            info["is_success"] = done and not failed
        info["elapsed_seconds"] = round(float(env.data.time) - self.started_at, 3)
        if done:
            self.requires_reset = intent == "cross" or bool(info["is_fallen"] or info.get("out_of_bounds"))
            if not info["is_success"]:
                info["reason"] = ("fall" if info["is_fallen"] else "boundary" if info.get("out_of_bounds")
                                  else "gesture" if intent == "wave" else "timeout")
            self.stop()
        dt = env.frame_skip * env.action_repeat * env.model.opt.timestep
        return dt, reward, done, info

    def is_open(self):
        return self.env.viewer is None or self.env.viewer.is_running()

    def close(self):
        if self.camera is not None:
            self.camera.close()
        self.env.close()
