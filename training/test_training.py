"""Regression tests for training data, grading and checkpoint compatibility."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from evaluate_policy import ROOT, load_checkpoint, run_rollout, start_from_screenshot
from physics_policy_10m import (
    WindowDataset, attach_labels, behavior_cloning_loss, checkpoint_split,
    is_teacher_label, physics_loss, read_episode, split_episodes,
)
from refine_ppo import evaluate, reward_audit, selection_score
from refinement_envs import RefinedNavigationEnv
from terrain_env import FRONT_ATTEMPTS_PER_BARRIER, FRONT_STALL_STEPS, MidoriTerrainEnv
from stable_baselines3 import PPO


class TrainingTests(unittest.TestCase):
    def test_split_membership_survives_new_episodes_and_reordering(self):
        data = [{"id": str(i), "task": "walk_forward"} for i in range(12)]
        groups = split_episodes(data)
        manifest = {name: [e["id"] for e in group]
                    for name, group in zip(("train", "validation", "test"), groups)}
        reordered = [*reversed(data), {"id": "new", "task": "walk_forward"}]
        self.assertEqual(groups, checkpoint_split(reordered, manifest))
        with self.assertRaisesRegex(ValueError, "missing"):
            checkpoint_split(data[:-1], manifest)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            split_episodes([*data, data[0]])
        manifest["test"].append(manifest["train"][0])
        with self.assertRaisesRegex(ValueError, "disjoint"):
            checkpoint_split(data, manifest)

    def test_executed_action_is_distinct_from_label(self):
        row = {"applied_controller": "learned_policy"}
        self.assertFalse(is_teacher_label(row))
        self.assertTrue(is_teacher_label(row | {"target_label_source": "scripted_teacher"}))
        self.assertFalse(is_teacher_label({"target_label_source": "manual_joint_slider"}))

    def test_missing_data_does_not_create_fake_adjacent_training_pairs(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "state_action.csv"
            path.write_text("step_index\n0\n2\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Missing"):
                read_episode(path)

    def test_contiguous_step_indices_do_not_hide_missing_timestamps(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "state_action.csv"
            path.write_text("step_index,sim_time_s\n0,0.00\n1,0.04\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "timestamps"):
                read_episode(path)

    def test_physics_residual_uses_actual_recorded_intervals(self):
        intervals = torch.tensor([0.018, 0.022])
        velocities = torch.zeros((2, 18))
        next_velocity = velocities.clone()
        next_velocity[:, 2] = -9.81 * intervals
        contacts = torch.zeros((2, 4))
        forces = torch.zeros((2, 4))
        self.assertLess(float(physics_loss(next_velocity, forces, velocities, contacts, intervals, 0.828)), 1e-10)
        self.assertGreater(float(physics_loss(next_velocity, forces, velocities, contacts,
                                              torch.full((2,), 0.02), 0.828)), 0.005)
        episode = {"x": np.zeros((3, 54), dtype=np.float32), "y": np.zeros((3, 12), dtype=np.float32),
                   "v": np.zeros((3, 18), dtype=np.float32), "contact": np.zeros((3, 4), dtype=np.float32),
                   "dt": intervals.numpy()}
        dataset = attach_labels(WindowDataset([episode], np.zeros(54), np.ones(54), 64), [episode])
        self.assertAlmostEqual(float(dataset[0][-1]), 0.018)
        self.assertAlmostEqual(float(dataset[1][-1]), 0.022)

    def test_shared_loss_includes_smoothness_and_same_dynamics_beta(self):
        target = torch.zeros((1, 12))
        next_velocity = torch.zeros((1, 18))
        next_velocity[0, 2] = -9.81 * 0.02
        velocity = torch.zeros((1, 18))
        intervals = torch.tensor([0.02])
        contacts = torch.zeros((1, 4))
        forces = torch.zeros((1, 4))
        outputs = (target, next_velocity, forces, torch.ones_like(target))
        loss = behavior_cloning_loss(outputs, target, target, next_velocity, velocity, contacts, intervals, 0.828)
        self.assertAlmostEqual(float(loss), 0.005 * 0.5, places=6)
        # beta=0.5 gives 0.25 mean error at |e|=0.5 when all 18 entries differ.
        predicted = next_velocity + 0.5
        # Compare against the independently evaluated full expression.
        expected = (0.20 * torch.nn.functional.smooth_l1_loss(predicted, next_velocity, beta=0.5)
                    + 0.10 * physics_loss(predicted, forces, velocity, contacts, intervals, 0.828)
                    + 0.005 * 0.5)
        loss = behavior_cloning_loss((target, predicted, forces, outputs[3]), target, target,
                                     next_velocity, velocity, contacts, intervals, 0.828)
        self.assertAlmostEqual(float(loss), float(expected), places=6)

    def test_real_10m_checkpoint_and_teacher_honor_direction(self):
        torch.set_num_threads(1)
        model, checkpoint = load_checkpoint(ROOT / "training/best_policy_10m.pt")
        for command, sign in (("forward", 1), ("backward", -1)):
            ctx = start_from_screenshot(ROOT / "mujoco/hello.xml", 3, 1, model, checkpoint)
            report = run_rollout(ctx, "teacher_forced", command=command)
            self.assertGreater(report["forward_displacement_m"] * sign, 0)
            self.assertEqual(report["sample_count_at_50hz"], 150)
            self.assertTrue(np.isfinite(report["teacher_forced_mean_target_error_deg"]))
            self.assertTrue(np.all(ctx["data"].ctrl <= ctx["model"].actuator_ctrlrange[:, 1]))
            self.assertTrue(np.all(ctx["data"].ctrl >= ctx["model"].actuator_ctrlrange[:, 0]))

    def test_completed_wave_is_not_a_failed_timeout(self):
        torch.set_num_threads(1)
        model = PPO.load(ROOT / "training/refinement_20261128/wave/best_model.zip", device="cpu")
        report = evaluate(model, "wave", 0.025, [20000], compare_gamma=1.0)
        self.assertEqual(report["successes"], 1)
        self.assertEqual(report["timeouts"], 0)
        self.assertTrue(report["rows"][0]["terminated"])
        self.assertFalse(report["rows"][0]["truncated"])
        self.assertAlmostEqual(report["rows"][0]["return"], sum(report["rows"][0]["reward_terms"].values()))
        self.assertAlmostEqual(report["rows"][0]["return"], report["rows"][0]["comparison_discounted_return"])
        self.assertEqual(report["comparison_gamma"], 1.0)

    def test_reward_audit_and_safety_tiebreak(self):
        rows = [{"return": 9, "success": True}, {"return": 12, "success": False},
                {"return": -6, "success": False}, {"return": 15, "success": True}]
        summary = reward_audit(rows)
        self.assertEqual(summary["failed_outranks_success_pairs"], 1)
        self.assertEqual(summary["positive_return_failures"], 1)
        report = {"success_rate": 0.5, "falls": 0, "boundary_exits": 0, "mean_return": 1}
        self.assertGreater(selection_score(report), selection_score(report | {"falls": 1, "mean_return": 100}))
        self.assertGreater(selection_score(report), selection_score(report | {"boundary_exits": 1, "mean_return": 100}))

    def test_reject_invalid_navigation_state_and_actions(self):
        env = RefinedNavigationEnv()
        self.addCleanup(env.close)
        for options in ({"goal_xy": (np.nan, 0)}, {"start_xy": (0, np.inf)}, {"start_yaw": np.nan}):
            with self.assertRaises(ValueError):
                env.reset(options=options)
        env.reset(seed=1)
        for action in (1.2, -1, True, 5):
            with self.assertRaises(ValueError):
                env.step(action)
        self.assertEqual(env.data.time, 0)


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.env = MidoriTerrainEnv(course=True, max_obstacle_height_m=0.025, front_recovery=True)
        self.addCleanup(self.env.close)

    def test_tall_benchmark_variant_preserves_other_terrain_and_initial_pose(self):
        _, info = self.env.reset(seed=12, options={"obstacles": 3})
        pose = self.env.data.qpos.copy()
        _, tall = self.env.reset(seed=12, options={"obstacles": 3, "first_barrier_height_m": 0.1})
        self.assertEqual(tall["layout"][0][1], 0.1)
        self.assertEqual(info["layout"][1:], tall["layout"][1:])
        self.assertEqual(info["friction_scale"], tall["friction_scale"])
        np.testing.assert_array_equal(pose, self.env.data.qpos)

    def test_recovery_is_bounded_and_disabled_on_tall_barriers(self):
        env = self.env
        for height in (0.10, 0.025):
            env.reset(seed=123, options={"first_barrier_height_m": height})
            env.data.qpos[env.root_qpos_address] = env.obstacle_x - 0.2
            self.assertFalse(env._recover_front())
            env.step_count = FRONT_STALL_STEPS - 1
            self.assertFalse(env._recover_front())
            for i in range(1, FRONT_ATTEMPTS_PER_BARRIER + 2):
                env.step_count = FRONT_STALL_STEPS * i
                env.recovery_crawl_steps = 0
                self.assertEqual(env._recover_front(), height == 0.025 and i <= FRONT_ATTEMPTS_PER_BARRIER)
        self.assertEqual(env.front_recoveries, FRONT_ATTEMPTS_PER_BARRIER)
        env.reset(seed=123)
        self.assertEqual(env.front_recoveries, 0)


if __name__ == "__main__":
    unittest.main()
