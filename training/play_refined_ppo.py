import argparse
from pathlib import Path
import sys
import time

import torch
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mujoco"))
from refinement_envs import make_refined_env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skill", choices=("climb", "wave", "navigation", "terrain", "course"), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--height", type=float, default=0.03)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20000)
    parser.add_argument("--obstacles", type=int, choices=(1, 2, 3))
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()
    if not args.model.is_file() or args.episodes < 1 or not 0.015 <= args.height <= 0.08:
        parser.error("Provide an existing model, positive episode count and height in [0.015, 0.08]")
    if args.obstacles is not None and args.skill not in ("terrain", "course"):
        parser.error("--obstacles is only supported for terrain/course playback")
    torch.set_num_threads(1)
    model = PPO.load(args.model, device="cpu")
    env = make_refined_env(args.skill, args.height, render_mode="human")
    dt = env.action_repeat * env.frame_skip * env.model.opt.timestep
    try:
        for episode in range(args.episodes):
            obs, info = env.reset(seed=args.seed + episode,
                                 options={"obstacles": args.obstacles} if args.obstacles is not None else None)
            print(f"Episode {episode + 1}: {info}")
            while env.viewer is not None and env.viewer.is_running():
                started = time.monotonic()
                action, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, info = env.step(action)
                if not args.fast:
                    time.sleep(max(0.0, dt - (time.monotonic() - started)))
                if terminated or truncated:
                    print(info)
                    break
            if env.viewer is None or not env.viewer.is_running():
                break
    finally:
        env.close()


if __name__ == "__main__":
    main()
