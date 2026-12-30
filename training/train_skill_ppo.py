from __future__ import annotations

import argparse
from pathlib import Path
import sys

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mujoco"))
from skill_envs import MidoriClimbSkillEnv, MidoriWaveSkillEnv


ENVIRONMENTS = {
    "wave": MidoriWaveSkillEnv,
    "climb": MidoriClimbSkillEnv,
}


def make_env(skill, output, rank, max_obstacle_height_m):
    def initialize():
        env = (
            MidoriClimbSkillEnv(max_obstacle_height_m=max_obstacle_height_m)
            if skill == "climb" else MidoriWaveSkillEnv()
        )
        monitor = output / "monitor" / f"{skill}_{rank}"
        monitor.parent.mkdir(parents=True, exist_ok=True)
        return Monitor(env, filename=str(monitor), info_keywords=("is_success", "is_fallen"))

    return initialize


def train(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env_fns = [make_env(args.skill, output, i, args.max_obstacle_height_m) for i in range(args.envs)]
    train_env = DummyVecEnv(env_fns) if args.envs == 1 else SubprocVecEnv(env_fns, start_method="spawn")
    eval_env = DummyVecEnv([make_env(args.skill, output, "eval", args.max_obstacle_height_m)])
    train_env.seed(args.seed)
    eval_env.seed(args.seed + 10000)
    callbacks = CallbackList([
        EvalCallback(
            eval_env,
            best_model_save_path=str(output / "best"),
            log_path=str(output / "eval"),
            eval_freq=max(args.eval_freq // args.envs, 1),
            n_eval_episodes=args.eval_episodes,
            deterministic=True,
            verbose=1,
        ),
        CheckpointCallback(
            save_freq=max(args.checkpoint_freq // args.envs, 1),
            save_path=str(output / "checkpoints"),
            name_prefix=f"{args.skill}_ppo",
            verbose=1,
        ),
    ])
    if args.resume:
        model = PPO.load(str(args.resume), env=train_env, device="cpu")
    else:
        model = PPO(
            "MlpPolicy",
            train_env,
            learning_rate=3e-4,
            n_steps=256,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            policy_kwargs={"net_arch": {"pi": [128, 128], "vf": [128, 128]}},
            seed=args.seed,
            device="cpu",
            verbose=1,
        )
    print(f"Training the {args.skill} skill for {args.timesteps:,} additional PPO decisions on CPU.")
    model.learn(
        total_timesteps=args.timesteps,
        callback=callbacks,
        log_interval=1,
        reset_num_timesteps=args.resume is None,
    )
    model.save(output / f"{args.skill}_ppo_final")
    print(f"Best evaluation checkpoint: {output / 'best' / 'best_model.zip'}")
    print(f"Final checkpoint: {output / (args.skill + '_ppo_final.zip')}")
    train_env.close()
    eval_env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skill", choices=tuple(ENVIRONMENTS), required=True)
    parser.add_argument("--timesteps", type=int, default=100000)
    parser.add_argument("--envs", type=int, default=1)
    parser.add_argument("--eval-freq", type=int, default=10000)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--checkpoint-freq", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-obstacle-height-m", type=float, default=0.015)
    args = parser.parse_args()
    if min(args.timesteps, args.envs, args.eval_freq, args.eval_episodes, args.checkpoint_freq) < 1:
        parser.error("timesteps, envs, eval-freq, eval-episodes, and checkpoint-freq must be positive")
    if args.resume is not None and not args.resume.is_file():
        parser.error(f"checkpoint not found: {args.resume}")
    if not 0.015 <= args.max_obstacle_height_m <= 0.08:
        parser.error("max-obstacle-height-m must be between 0.015 and 0.08")
    if args.output is None:
        output_name = "climb_straight" if args.skill == "climb" else args.skill
        args.output = ROOT / "training" / "skills_ppo" / output_name
    train(args)


if __name__ == "__main__":
    main()
