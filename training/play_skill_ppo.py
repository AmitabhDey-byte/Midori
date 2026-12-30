from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mujoco"))
from skill_envs import MidoriClimbSkillEnv, MidoriWaveSkillEnv


ENVIRONMENTS = {"wave": MidoriWaveSkillEnv, "climb": MidoriClimbSkillEnv}
DEFAULT_MODELS = {
    skill: ROOT / "training" / "skills_ppo" / run / "best" / "best_model.zip"
    for skill, run in {"wave": "wave_refined", "climb": "climb_3cm_foot_recovery"}.items()
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skill", choices=tuple(ENVIRONMENTS), required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--max-obstacle-height-m", type=float, default=0.03)
    args = parser.parse_args()
    model_path = args.model or DEFAULT_MODELS[args.skill]
    if not model_path.is_file():
        parser.error(f"checkpoint not found: {model_path}")
    if args.episodes < 1:
        parser.error("episodes must be positive")
    if not 0.015 <= args.max_obstacle_height_m <= 0.08:
        parser.error("max-obstacle-height-m must be between 0.015 and 0.08")
    model = PPO.load(str(model_path), device="cpu")
    env = (
        MidoriClimbSkillEnv(render_mode="human", max_obstacle_height_m=args.max_obstacle_height_m)
        if args.skill == "climb" else MidoriWaveSkillEnv(render_mode="human")
    )
    step_seconds = env.frame_skip * env.model.opt.timestep * env.action_repeat
    try:
        if model.observation_space != env.observation_space or model.action_space != env.action_space:
            parser.error(f"checkpoint is incompatible with the {args.skill} environment")
        print(f"Loaded {args.skill} policy: {model_path.resolve()}")
        for episode in range(args.episodes):
            observation, info = env.reset(seed=args.seed + episode)
            print(f"Episode {episode + 1}: {info}")
            deadline = time.monotonic()
            while env.viewer is not None and env.viewer.is_running():
                action, _ = model.predict(observation, deterministic=True)
                observation, _, terminated, truncated, info = env.step(action)
                if env.step_count % 10 == 0 or terminated or truncated:
                    print(info)
                if not args.fast:
                    deadline += step_seconds
                    delay = deadline - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                    else:
                        deadline = time.monotonic()
                if terminated or truncated:
                    break
            if env.viewer is None or not env.viewer.is_running():
                break
    finally:
        env.close()


if __name__ == "__main__":
    main()
