"""Paired evaluation of front-foot stall recovery with the same checkpoint and courses."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from stable_baselines3 import PPO

from refine_ppo import ROOT, evaluate
from terrain_env import VERSION, MidoriTerrainEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path,
                        default=ROOT / "training/terrain_curriculum_20261128/course_low/best_model.zip")
    parser.add_argument("--seed", type=int, default=52000)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.seed < 0 or args.episodes < 1 or args.output.exists():
        parser.error("Choose a nonnegative seed, positive episode count and new output file")
    torch.set_num_threads(1)
    model = PPO.load(args.model, device="cpu")
    seeds = range(args.seed, args.seed + args.episodes)
    result = {"checkpoint_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
              "reward_version": VERSION, "max_height_m": 0.025,
              "seed_start": args.seed, "episodes_per_mode": args.episodes}
    for name, enabled in [("baseline", False), ("recovery", True)]:
        def make_env():
            return MidoriTerrainEnv(course=True, max_obstacle_height_m=0.025, front_recovery=enabled)

        report = evaluate(model, "course", 0.025, seeds, make_env)
        result[name] = report
        print(name, {k: v for k, v in report.items() if k != "rows"}, flush=True)
    pairs = list(zip(result["baseline"]["rows"], result["recovery"]["rows"], strict=True))
    result["rescued"] = [a["seed"] for a, b in pairs if not a["success"] and b["success"]]
    result["regressed"] = [a["seed"] for a, b in pairs if a["success"] and not b["success"]]
    print("Rescued", result["rescued"], "Regressed", result["regressed"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
