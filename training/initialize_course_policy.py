import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mujoco"))
from terrain_env import MidoriTerrainEnv


def combine(climb, navigation, env):
    for model, size, actions in [(climb, 63, 4), (navigation, 59, 5)]:
        if model.observation_space.shape != (size,) or model.action_space.n != actions:
            raise ValueError("Expected 63/4 climbing and 59/5 navigation checkpoints")
        if model.policy_kwargs.get("net_arch") != {"pi": [128, 128], "vf": [128, 128]}:
            raise ValueError("This transfer requires the existing two-layer 128-wide policies")
        if not all(isinstance(model.policy.mlp_extractor.policy_net[i], torch.nn.Tanh) for i in (1, 3)):
            raise ValueError("This transfer requires Tanh activations")
    merged = PPO("MlpPolicy", env, device="cpu", learning_rate=1e-4,
                 n_steps=climb.n_steps, batch_size=climb.batch_size, n_epochs=climb.n_epochs,
                 gamma=climb.gamma, gae_lambda=climb.gae_lambda, clip_range=0.2,
                 ent_coef=0.01, vf_coef=climb.vf_coef, max_grad_norm=climb.max_grad_norm,
                 policy_kwargs={"net_arch": {"pi": [256, 256], "vf": [128, 128]}}, seed=384)
    c, n = climb.policy.state_dict(), navigation.policy.state_dict()
    state = merged.policy.state_dict()
    for key in state:
        if key.startswith(("mlp_extractor.value_net.", "value_net.")):
            state[key] = c[key].clone()
    prefix = "mlp_extractor.policy_net."
    state[prefix + "0.weight"].zero_()
    state[prefix + "0.weight"][:128] = c[prefix + "0.weight"]
    state[prefix + "0.weight"][128:, :59] = n[prefix + "0.weight"]
    state[prefix + "0.bias"] = torch.cat([c[prefix + "0.bias"], n[prefix + "0.bias"]])
    state[prefix + "2.weight"] = torch.block_diag(c[prefix + "2.weight"], n[prefix + "2.weight"])
    state[prefix + "2.bias"] = torch.cat([c[prefix + "2.bias"], n[prefix + "2.bias"]])
    for command, nav_index in enumerate((1, 3, 4)):
        for clearance in range(4):
            row = 4 * command + clearance
            state["action_net.weight"][row] = torch.cat([c["action_net.weight"][clearance], n["action_net.weight"][nav_index]])
            state["action_net.bias"][row] = c["action_net.bias"][clearance] + n["action_net.bias"][nav_index]
    merged.policy.load_state_dict(state)
    merged.num_timesteps = climb.num_timesteps
    return merged


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--climb", type=Path, required=True)
    parser.add_argument("--navigation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix != ".zip" or args.output.exists():
        parser.error("Use a new output .zip path")
    torch.set_num_threads(1)
    climb = PPO.load(args.climb, device="cpu")
    navigation = PPO.load(args.navigation, device="cpu")
    env = MidoriTerrainEnv(course=True)
    try:
        model = combine(climb, navigation, env)
        with torch.no_grad():
            for seed in range(20):
                obs, _ = env.reset(seed=seed)
                obs, _, _, _, _ = env.step(seed % 12)
                batch = torch.as_tensor(obs[None])
                clear_logits = climb.policy.get_distribution(batch).distribution.logits
                nav_logits = navigation.policy.get_distribution(batch[:, :59]).distribution.logits[:, [1, 3, 4]]
                expected = torch.softmax((nav_logits[:, :, None] + clear_logits[:, None, :]).reshape(1, 12), dim=1)
                actual = model.policy.get_distribution(batch).distribution.probs
                torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(model.policy.predict_values(batch), climb.policy.predict_values(batch))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        model.save(args.output)
        manifest = {"kind": "climb_navigation_logit_product", "climb": str(args.climb),
                    "navigation": str(args.navigation), "verified_states": 20,
                    "parameters": sum(p.numel() for p in model.policy.parameters()),
                    "climb_sha256": hashlib.sha256(args.climb.read_bytes()).hexdigest(),
                    "navigation_sha256": hashlib.sha256(args.navigation.read_bytes()).hexdigest(),
                    "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(json.dumps(manifest, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
