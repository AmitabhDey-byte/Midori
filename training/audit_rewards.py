"""Run learned and deliberately simple policies through the same reward checks."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from refine_ppo import ROOT, evaluate, reward_audit
from refinement_envs import make_refined_env
from terrain_env import MidoriTerrainEnv


CHECKPOINTS = {
    "navigation": ROOT / "training/refinement_20261128/navigation/best_model.zip",
    "wave": ROOT / "training/refinement_20261128/wave/best_model.zip",
    "course": ROOT / "training/terrain_curriculum_20261128/course_low/best_model.zip",
}


class ConstantPolicy:
    """Return one action at every decision, regardless of the observation."""

    def __init__(self, action, gamma=0.99):
        self.action = np.asarray(action)
        self.gamma = gamma

    def predict(self, observation, deterministic=True):
        return self.action.copy(), None


BASELINES = {
    "navigation": {"idle": 0, "always_forward": 1, "always_turn_left": 3},
    "wave": {"idle_joints": np.zeros(2, dtype=np.float32),
             "fixed_raised_leg": np.array([0.0, -1.0], dtype=np.float32)},
    "course": {"low_clearance": 0, "high_clearance": 3, "always_turn_left": 7},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skill", choices=CHECKPOINTS, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--seed", type=int, default=94000)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--compare-gamma", type=float, help="Recompute discounted returns on the same trajectories")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.seed < 0 or args.episodes < 1 or args.output.exists():
        parser.error("Choose nonnegative seeds, positive episode count and a new output file")
    if args.compare_gamma is not None and not 0 < args.compare_gamma <= 1:
        parser.error("Comparison gamma must be in (0, 1]")
    path = args.model or CHECKPOINTS[args.skill]
    torch.set_num_threads(1)
    model = PPO.load(path, device="cpu")
    height = 0.025

    def make_env():
        if args.skill == "course":
            return MidoriTerrainEnv(course=True, max_obstacle_height_m=height, front_recovery=True)
        return make_refined_env(args.skill, height)

    env = make_env()
    try:
        if model.observation_space != env.observation_space or model.action_space != env.action_space:
            parser.error("Model input or action space does not match the environment")
        version = env.reward_version
    finally:
        env.close()

    seeds = range(args.seed, args.seed + args.episodes)
    report = {
        "skill": args.skill,
        "reward_version": version,
        "checkpoint": path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name,
        "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "seed_start": args.seed,
        "episodes_per_policy": args.episodes,
        "front_recovery": args.skill == "course",
        "policies": {},
    }
    for name, policy in [("learned", model), *[(n, ConstantPolicy(a, model.gamma)) for n, a in BASELINES[args.skill].items()]]:
        result = evaluate(policy, args.skill, height, seeds, make_env, compare_gamma=args.compare_gamma)
        report["policies"][name] = result
        print(name, {k: v for k, v in result.items() if k not in ("rows", "reward_audit")}, flush=True)
    rows = [row for result in report["policies"].values() for row in result["rows"]]
    report["combined_audit"] = reward_audit(rows)
    if args.compare_gamma is not None:
        report["comparison_gamma"] = args.compare_gamma
        report["combined_comparison_audit"] = reward_audit([
            row | {"discounted_return": row["comparison_discounted_return"]} for row in rows
        ])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("Reward audit", report["combined_audit"])


if __name__ == "__main__":
    main()
