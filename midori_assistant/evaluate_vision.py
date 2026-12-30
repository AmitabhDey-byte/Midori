import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from .camera_course import CameraCourseEnv, load_terrain_vision, vision_files
from .perception import VisionError, VisionGate
from .simulation import POLICIES, RobotCamera, make_refined_env


def rollout(env, policy, seed, vision, capture, threshold, blocked):
    # Set the obstacle before the first camera sample, keeping the rest of the
    # randomized course and the initial robot pose identical across both runs.
    options = {"first_barrier_height_m": float(np.random.default_rng(seed).uniform(0.085, 0.125))} if blocked else None
    gate = VisionGate(threshold) if vision is not None else None
    classify = env.classify_latest if isinstance(env, CameraCourseEnv) else lambda: vision.classify(capture())
    decision = None
    stopped = None
    truncated = False
    info = {}
    try:
        obs, _ = env.reset(seed=seed, options=options)
        if blocked:
            env.tracked_barrier = env.course_geoms[0]
        while True:
            if gate is not None:
                reading = gate.poll(env.data.time, classify)
                if gate.stop_reason is not None:
                    stopped = gate.stop_reason
                    decision = reading
                    break
            action, _ = policy.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated or env.barrier_contact:
                break
    except VisionError as exc:
        # The camera-conditioned policy samples during reset and step, before
        # the next gate poll. Attribute those failures to the sensor as well.
        stopped = "vision_error"
        decision = {"error": str(exc)}
    return {
        "seed": seed,
        "blocked": blocked,
        "barrier_heights_m": [height for _, height, _ in env.layout],
        "course_completed": bool(info.get("is_success", False)),
        "detected_blockage": stopped == "vision_stopped",
        "stopped_before_contact": bool(blocked and stopped == "vision_stopped" and not env.barrier_contact),
        "sensor_error": stopped == "vision_error",
        "blocked_barrier_contact": env.barrier_contact,
        "fallen": bool(info.get("is_fallen", False)),
        "corridor_exit": bool(info.get("corridor_exit", False)),
        "timed_out": bool(truncated),
        "seconds": round(env.data.time, 3),
        "stop_reading": decision,
    }


def summarize(rows):
    passable = [r for r in rows if not r["blocked"]]
    blocked = [r for r in rows if r["blocked"]]
    return {
        "passable_episodes": len(passable),
        "passable_completions": sum(r["course_completed"] for r in passable),
        "false_stops": sum(r["detected_blockage"] for r in passable),
        "blocked_episodes": len(blocked),
        "blocked_stops_before_contact": sum(r["stopped_before_contact"] for r in blocked),
        "blocked_contacts": sum(r["blocked_barrier_contact"] for r in blocked),
        "sensor_errors": sum(r["sensor_error"] for r in rows),
        "falls": sum(r["fallen"] for r in rows),
        "corridor_exits": sum(r["corridor_exit"] for r in rows),
        "timeouts": sum(r["timed_out"] for r in rows),
        "rows": rows,
    }


def evaluate(policy_path, vision, args, *, conditioned=False):
    policy = PPO.load(policy_path, device="cpu")
    env = (CameraCourseEnv(vision, max_obstacle_height_m=args.height) if conditioned
           else make_refined_env("course", args.height))
    camera = None
    try:
        if policy.observation_space != env.observation_space or policy.action_space != env.action_space:
            raise ValueError(f"Unsupported course policy spaces in {policy_path}")
        if vision is not None and not conditioned:
            camera = RobotCamera(env.model)

        def capture():
            return env.capture() if conditioned else camera.capture(env.data)

        rows = [
            rollout(env, policy, seed, vision, capture, args.threshold, blocked)
            for seed in range(args.seed, args.seed + args.episodes)
            for blocked in (False, True)
        ]
        return summarize(rows)
    finally:
        if camera is not None:
            camera.close()
        env.close()


def main():
    parser = argparse.ArgumentParser(description="Evaluate the same passable and blocked courses with and without vision")
    parser.add_argument("--vision-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy", type=Path, default=POLICIES["course"])
    parser.add_argument("--candidate", type=Path, help="Optional 67-input camera-conditioned course checkpoint")
    parser.add_argument("--height", type=float, default=0.025)
    parser.add_argument("--threshold", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=83000)
    parser.add_argument("--episodes", type=int, default=20)
    args = parser.parse_args()
    if (args.episodes < 1 or args.seed < 0 or not 0 < args.threshold <= 1 or not 0.015 <= args.height <= 0.08
            or args.output.exists()):
        parser.error("Provide valid counts, threshold, height and a new output path")
    torch.set_num_threads(2)
    vision = load_terrain_vision(args.vision_model)
    report = {
        "settings": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "vision_sha256": vision_files(args.vision_model),
        "source_policy_sha256": hashlib.sha256(args.policy.read_bytes()).hexdigest(),
    }
    report["baseline"] = evaluate(args.policy, None, args)
    report["vision_gate"] = evaluate(args.policy, vision, args)
    if args.candidate is not None:
        report["candidate_sha256"] = hashlib.sha256(args.candidate.read_bytes()).hexdigest()
        report["camera_policy_and_gate"] = evaluate(args.candidate, vision, args, conditioned=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    for mode in ("baseline", "vision_gate", "camera_policy_and_gate"):
        if mode in report:
            print(mode, {key: value for key, value in report[mode].items() if key != "rows"})
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
