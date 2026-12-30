from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mujoco"))
from refinement_envs import RefinedClimbEnv, RefinedWaveEnv
from skill_envs import MidoriClimbSkillEnv, MidoriWaveSkillEnv


class RewardRegressionTests(unittest.TestCase):
    def setUp(self):
        self.env = RefinedClimbEnv(max_obstacle_height_m=0.03)
        self.env.reset(seed=11)
        self.info = {"is_success": True, "is_fallen": False, "out_of_bounds": False,
                     "chassis_obstacle_collision": False, "rear_foot_recovery": False}
        self.env.data.qpos[self.env.root_qpos_address] = 0.85
        self.env.data.geom_xpos[self.env.foot_geom_ids, 0] = 0.85
        self.env.data.qvel[:] = 0

    def tearDown(self):
        self.env.close()

    def step(self, contacts, fully_clear=True):
        with patch.object(MidoriClimbSkillEnv, "step", return_value=(np.zeros(63), 999, True, False, self.info.copy())), \
             patch.object(self.env, "_foot_contacts", return_value=np.array(contacts)), \
             patch.object(self.env, "_fully_clear", return_value=fully_clear), \
             patch.object(self.env, "_body_rotation", return_value=np.eye(3)):
            return self.env.step(0)

    def test_airborne_crossing_is_not_success(self):
        for _ in range(6):
            _, _, terminated, _, info = self.step([0, 0, 0, 0])
            self.assertFalse(terminated)
            self.assertFalse(info["is_success"])
            self.assertEqual(info["reward_terms"]["landed_foot"], 0)

    def test_success_needs_five_stable_decisions(self):
        for i in range(5):
            _, _, _, _, info = self.step([1, 1, 1, 1])
            self.assertEqual(info["is_success"], i == 4)

    def test_uncleared_limb_blocks_success(self):
        for _ in range(6):
            _, _, _, _, info = self.step([1, 1, 1, 1], fully_clear=False)
            self.assertFalse(info["is_success"])

    def test_out_of_bounds_cannot_receive_success(self):
        self.info["out_of_bounds"] = True
        self.env.stable_steps = 4
        _, _, terminated, _, info = self.step([1, 1, 1, 1])
        self.assertTrue(terminated)
        self.assertFalse(info["is_success"])
        self.assertEqual(info["reward_terms"]["terminal"], -25)

    def test_backtracking_cannot_farm_progress_or_landings(self):
        self.step([1, 1, 1, 1])
        self.env.data.qpos[self.env.root_qpos_address] = 0.75
        self.step([1, 1, 1, 1])
        self.env.data.qpos[self.env.root_qpos_address] = 0.85
        _, _, _, _, info = self.step([1, 1, 1, 1])
        self.assertEqual(info["reward_terms"]["progress"], 0)
        self.assertEqual(info["reward_terms"]["landed_foot"], 0)

    def test_standing_still_is_not_a_successful_wave(self):
        env = RefinedWaveEnv()
        try:
            env.reset(seed=11)
            env.data.time = 8.0
            info = {"is_success": True, "is_fallen": False, "wave_foot_contact": False, "support_contacts": 3}
            with patch.object(MidoriWaveSkillEnv, "step", return_value=(np.zeros(52), 10, False, True, info)):
                _, _, _, _, result = env.step(np.zeros(2))
                self.assertFalse(result["is_success"])
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
