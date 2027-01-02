import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "mujoco"))
from refinement_envs import make_refined_env


def adapt_course_policy(model, env):
    camera_transfer = (model.observation_space.shape == (63,) and env.observation_space.shape == (67,)
                       and getattr(model.action_space, "n", None) == 12 and env.action_space.n == 12)
    if model.observation_space != env.observation_space and not camera_transfer:
        raise ValueError("Checkpoint observations do not match this environment")
    if model.action_space == env.action_space and not camera_transfer:
        return model
    if not camera_transfer and (getattr(model.action_space, "n", None) != 4 or getattr(env.action_space, "n", None) != 12):
        raise ValueError("Only four-clearance to twelve-course-action transfer is supported")
    adapted = PPO(model.policy_class, env, device="cpu", learning_rate=1e-4,
                  n_steps=model.n_steps, batch_size=model.batch_size, n_epochs=model.n_epochs,
                  gamma=model.gamma, gae_lambda=model.gae_lambda, clip_range=0.2,
                  ent_coef=0.01, vf_coef=model.vf_coef, max_grad_norm=model.max_grad_norm,
                  policy_kwargs=model.policy_kwargs, seed=182, verbose=0)
    state = model.policy.state_dict()
    if camera_transfer:
        for subnet in ("policy_net", "value_net"):
            key = f"mlp_extractor.{subnet}.0.weight"
            if key not in state or state[key].shape[1] != 63:
                raise ValueError("Camera transfer requires the existing flattened-input MLP policy")
            state[key] = torch.nn.functional.pad(state[key], (0, 4))
    else:
        state["action_net.weight"] = state["action_net.weight"].repeat(3, 1)
        state["action_net.bias"] = state["action_net.bias"].repeat(3)
        state["action_net.bias"][4:] -= 3.0
    adapted.policy.load_state_dict(state)
    adapted.num_timesteps = model.num_timesteps
    return adapted


def evaluate(model, skill, height, seeds, make_env=None, compare_gamma=None):
    gamma = float(getattr(model, "gamma", 0.99))
    if compare_gamma is not None and not 0 < compare_gamma <= 1:
        raise ValueError("Comparison discount must be in (0, 1]")
    env = make_env() if make_env else make_refined_env(skill, height)
    rows = []
    try:
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            total = 0.0
            discounted_return = 0.0
            discount = 1.0
            comparison_return = 0.0
            comparison_discount = 1.0
            component_totals = {}
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                terms = info.get("reward_terms", {})
                if not terms or not np.isfinite(reward) or not all(np.isfinite(v) for v in terms.values()):
                    raise ValueError("Evaluation requires a finite reward breakdown")
                if not np.isclose(reward, sum(terms.values()), rtol=1e-8, atol=1e-8):
                    raise ValueError(f"Reward breakdown does not match returned reward at seed {seed}, step {env.step_count}")
                for name, value in terms.items():
                    component_totals[name] = component_totals.get(name, 0.0) + float(value)
                discounted_return += discount * float(reward)
                discount *= gamma
                if compare_gamma is not None:
                    comparison_return += comparison_discount * float(reward)
                    comparison_discount *= compare_gamma
                total += reward
                done = terminated or truncated
            success = bool(info["is_success"])
            row = {"seed": seed, "return": total, "steps": env.step_count,
                   "success": success, "fallen": bool(info["is_fallen"]),
                   "discounted_return": discounted_return, "reward_terms": component_totals,
                   "terminated": bool(terminated),
                   "truncated": bool(truncated), "timeout": bool(truncated and not success),
                   "seconds": float(info["episode_seconds"])}
            if compare_gamma is not None:
                row["comparison_discounted_return"] = comparison_return
            for key in ("obstacle_height_m", "recovery_count", "landed_feet", "stable_steps",
                        "geometric_success_seen", "corridor_exit", "yaw_mae_deg", "knee_mae_deg",
                        "wave_amplitude_deg", "airborne_fraction", "supported_fraction",
                        "completed_obstacles", "obstacles", "course_fraction", "total_recoveries",
                        "front_recoveries", "friction_scale", "out_of_bounds", "goal_distance_m",
                        "gesture_finished"):
                if key in info:
                    row[key] = info[key]
            rows.append(row)
    finally:
        env.close()
    if not rows:
        raise ValueError("At least one evaluation seed is required")
    report = {"episodes": len(rows), "successes": sum(r["success"] for r in rows),
            "timeouts": sum(r["timeout"] for r in rows),
            "falls": sum(r["fallen"] for r in rows), "success_rate": float(np.mean([r["success"] for r in rows])),
            "boundary_exits": sum(bool(r.get("out_of_bounds") or r.get("corridor_exit")) for r in rows),
            "mean_return": float(np.mean([r["return"] for r in rows])),
            "discount_gamma": gamma,
            "mean_seconds": float(np.mean([r["seconds"] for r in rows])),
            "reward_audit": reward_audit(rows), "rows": rows}
    if compare_gamma is not None:
        report["comparison_gamma"] = compare_gamma
        report["comparison_reward_audit"] = reward_audit([
            row | {"discounted_return": row["comparison_discounted_return"]} for row in rows
        ])
    return report


def reward_audit(rows):
    """Flag failed episodes that receive a higher return than a successful one."""
    successes = [row["return"] for row in rows if row["success"]]
    failures = [row["return"] for row in rows if not row["success"]]
    audit = {
        "successful_min_return": min(successes, default=None),
        "failed_max_return": max(failures, default=None),
        "positive_return_failures": sum(value > 0 for value in failures),
        "failed_outranks_success_pairs": sum(failed > success for failed in failures for success in successes),
    }
    if all("discounted_return" in row for row in rows):
        successes = [row["discounted_return"] for row in rows if row["success"]]
        failures = [row["discounted_return"] for row in rows if not row["success"]]
        audit.update(successful_min_discounted_return=min(successes, default=None),
                     failed_max_discounted_return=max(failures, default=None),
                     positive_discounted_return_failures=sum(value > 0 for value in failures),
                     discounted_failed_outranks_success_pairs=sum(
                         failed > success for failed in failures for success in successes))
    return audit


def selection_score(report):
    # A checkpoint that trades a timeout for a fall has not improved at the
    # same completion rate. Reward is only the last tie-breaker.
    return (report["success_rate"], -report["falls"], -report["boundary_exits"], report["mean_return"])


class FixedEvaluation(BaseCallback):
    def __init__(self, args, initial, make_env):
        super().__init__()
        self.args = args
        self.best_score = selection_score(initial)
        self.best_checkpoint = "initial_model.zip"
        self.records = []
        self.started_at_steps = 0
        self.make_env = make_env

    def _on_training_start(self):
        self.started_at_steps = self.num_timesteps

    def _on_step(self):
        added = self.num_timesteps - self.started_at_steps
        if added % self.args.eval_freq == 0:
            self.validate(f"checkpoint_{self.num_timesteps}.zip")
        return True

    def validate(self, checkpoint):
        """Compare each candidate on the same seeds, including the final update."""
        report = evaluate(self.model, self.args.skill, self.args.height,
                          range(self.args.val_seed, self.args.val_seed + self.args.eval_episodes), self.make_env)
        report.update(total_decisions=self.num_timesteps, checkpoint=checkpoint)
        self.records.append(report)
        score = selection_score(report)
        self.model.save(self.args.output / checkpoint)
        if score > self.best_score:
            self.best_score = score
            self.best_checkpoint = checkpoint
            self.model.save(self.args.output / "best_model")
        (self.args.output / "validation.json").write_text(json.dumps(self.records, indent=2), encoding="utf-8")
        added = self.num_timesteps - self.started_at_steps
        print(f"{added:,} added decisions: {report['successes']}/{report['episodes']} validation successes; "
              f"{report['falls']} falls; mean {report['mean_seconds']:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skill", choices=("climb", "wave", "navigation", "terrain", "course"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timesteps", type=int, default=60000)
    parser.add_argument("--gamma", type=float, help="Override checkpoint discount for a new refinement run")
    parser.add_argument("--height", type=float, default=0.03)
    parser.add_argument("--eval-freq", type=int, default=10000)
    parser.add_argument("--eval-episodes", type=int, default=6)
    parser.add_argument("--test-episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=81)
    parser.add_argument("--val-seed", type=int, default=10000)
    parser.add_argument("--test-seed", type=int, default=20000)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--vision-model", type=Path, help="Append camera scores from an exported Midori vision model")
    args = parser.parse_args()
    if not args.checkpoint.is_file() or min(args.timesteps, args.eval_freq, args.eval_episodes, args.test_episodes) < 1:
        parser.error("Provide an existing checkpoint and positive counts")
    if not 0.015 <= args.height <= 0.08:
        parser.error("height must be between 0.015 and 0.08 metres")
    if args.gamma is not None and not 0 < args.gamma <= 1:
        parser.error("gamma must be in (0, 1]")
    if args.vision_model is not None and args.skill != "course":
        parser.error("--vision-model is only supported for the course skill")
    if not 0 <= args.seed < 2**32 or min(args.val_seed, args.test_seed) < 0:
        parser.error("Use a 32-bit unsigned training seed and nonnegative evaluation seeds")
    if args.val_seed < args.test_seed + args.test_episodes and args.test_seed < args.val_seed + args.eval_episodes:
        parser.error("Validation and test seeds must be disjoint")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("Use a new output folder to preserve the previous run")
    torch.set_num_threads(1)
    if args.vision_model is None:
        def make_env():
            return make_refined_env(args.skill, args.height)
    else:
        from midori_assistant.camera_course import CameraCourseEnv, OBSERVATION_FIELDS, load_terrain_vision, vision_files

        try:
            vision = load_terrain_vision(args.vision_model)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            parser.error(str(exc))

        def make_env():
            return CameraCourseEnv(vision, max_obstacle_height_m=args.height)

    load_options = {} if args.gamma is None else {"gamma": args.gamma}
    model = PPO.load(args.checkpoint, device="cpu", **load_options)
    original_actions = int(model.action_space.n) if hasattr(model.action_space, "n") else None
    probe = make_env()
    try:
        model = adapt_course_policy(model, probe)
        version = probe.reward_version
    finally:
        probe.close()
    manifest = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    manifest.update(reward_version=version, checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                    effective_gamma=float(model.gamma),
                    initial_decisions=int(model.num_timesteps), observation_size=int(model.observation_space.shape[0]),
                    original_actions=original_actions,
                    action_size=int(model.action_space.n) if hasattr(model.action_space, "n") else None)
    sources = ["mujoco/terrain_env.py", "mujoco/refinement_envs.py", "mujoco/skill_envs.py", "mujoco/gait.py", "mujoco/goal_navigation_env.py", "mujoco/hello.xml", "training/refine_ppo.py", "training/initialize_course_policy.py"]
    if args.vision_model is not None:
        manifest["camera_observation_fields"] = OBSERVATION_FIELDS
        manifest["vision_model_sha256"] = vision_files(args.vision_model)
        sources += ["midori_assistant/camera_course.py", "midori_assistant/perception.py", "mujoco/camera.py"]
    for source in sources:
        content = (ROOT / source).read_bytes()
        target = args.output / "source" / source
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        manifest[source + "_sha256"] = hashlib.sha256(content).hexdigest()
    (args.output / "run.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    started = time.monotonic()
    initial = evaluate(model, args.skill, args.height, range(args.val_seed, args.val_seed + args.eval_episodes), make_env)
    print(f"Baseline under stricter rules: {initial['successes']}/{initial['episodes']}; "
          f"{initial['falls']} falls; mean {initial['mean_seconds']:.1f}s", flush=True)
    (args.output / "baseline_validation.json").write_text(json.dumps(initial, indent=2), encoding="utf-8")
    model.save(args.output / "best_model")
    model.save(args.output / "initial_model")
    selected = "initial_model.zip"
    if not args.eval_only:
        env = DummyVecEnv([lambda: Monitor(make_env(),
                                           str(args.output / "train.monitor.csv"),
                                           info_keywords=("is_success", "is_fallen"))])
        env.seed(args.seed)
        model.set_env(env)
        model.set_random_seed(args.seed)
        model.learning_rate = 1e-4
        model.lr_schedule = lambda _: 1e-4
        model.ent_coef = 0.01
        model.verbose = 0
        callback = FixedEvaluation(args, initial, make_env)
        try:
            model.learn(args.timesteps, callback=callback, reset_num_timesteps=False)
            # Step callbacks run while collecting data, before the PPO update.
            # A short run may never trigger a periodic checkpoint at all.
            callback.validate("final_model.zip")
            selected = callback.best_checkpoint
        except KeyboardInterrupt:
            model.save(args.output / "interrupted_model")
            print("Interrupted model saved.", flush=True)
            return
        finally:
            env.close()
    best = PPO.load(args.output / "best_model.zip", device="cpu")
    test_seeds = range(args.test_seed, args.test_seed + args.test_episodes)
    baseline_test = evaluate(PPO.load(args.output / "initial_model.zip", device="cpu"), args.skill, args.height, test_seeds, make_env)
    candidate_test = (baseline_test if selected == "initial_model.zip"
                      else evaluate(best, args.skill, args.height, test_seeds, make_env))
    result = {"baseline": baseline_test, "candidate": candidate_test,
              "elapsed_seconds": time.monotonic() - started, "reward_version": version,
              "selected_checkpoint": selected,
              "selected_checkpoint_decisions": int(best.num_timesteps),
              "final_checkpoint_decisions": int(model.num_timesteps),
              "additional_training_decisions": int(model.num_timesteps) - manifest["initial_decisions"]}
    (args.output / "comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Held-out comparison: old {baseline_test['successes']}/{args.test_episodes}, "
          f"selected {candidate_test['successes']}/{args.test_episodes}; "
          f"selected falls {candidate_test['falls']}; total time {result['elapsed_seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
