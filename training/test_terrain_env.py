from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mujoco"))
from refinement_envs import RefinedClimbEnv
from terrain_env import MidoriTerrainEnv


class TerrainTests(unittest.TestCase):
    def setUp(self):
        self.env = MidoriTerrainEnv(course=True)
        self.env.reset(seed=123, options={"obstacles": 3})

    def tearDown(self):
        self.env.close()

    def complete_segment(self):
        info = {"is_success": True, "reward_terms": {"terminal": 40.0}}
        with patch.object(RefinedClimbEnv, "step", return_value=(np.zeros(63), 40., True, False, info)):
            return self.env.step(0)

    def test_partial_course_is_not_success_and_pose_is_preserved(self):
        self.env.step_count = 100
        self.env.data.time = 20.0
        pose = self.env.data.qpos.copy()
        _, reward, terminated, truncated, info = self.complete_segment()
        self.assertEqual(reward, 12.0)
        self.assertFalse(terminated or truncated or info["is_success"])
        self.assertEqual(info["completed_obstacles"], 1)
        self.assertEqual(self.env.obstacle_index, 1)
        self.assertEqual(self.env.step_count, 100)
        self.assertEqual(self.env.data.time, 20.0)
        np.testing.assert_array_equal(pose, self.env.data.qpos)

    def test_only_last_obstacle_completes_course(self):
        for i in range(3):
            _, reward, terminated, _, info = self.complete_segment()
            self.assertEqual(terminated, i == 2)
            self.assertEqual(info["is_success"], i == 2)
            self.assertEqual(reward, 40 if i == 2 else 12)
        self.assertEqual(info["completed_obstacles"], 3)
        with self.assertRaises(RuntimeError):
            self.env.step(0)
        self.env.reset(seed=123)
        self.assertFalse(self.env.episode_finished)

    def test_reset_is_reproducible_after_later_segment(self):
        a, info_a = self.env.reset(seed=123, options={"obstacles": 3})
        friction = self.env.model.geom_friction.copy()
        self.complete_segment()
        self.env.step(2)
        b, info_b = self.env.reset(seed=123, options={"obstacles": 3})
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(friction, self.env.model.geom_friction)
        self.assertEqual(info_a, info_b)
        self.assertEqual(self.env.obstacle_geom_id, self.env.course_geoms[0])

    def test_course_extends_bounds_without_allowing_side_escape(self):
        self.env.data.qpos[self.env.root_qpos_address:self.env.root_qpos_address + 2] = [2.0, 0]
        self.assertFalse(self.env._out_of_bounds())
        self.env.data.qpos[self.env.root_qpos_address + 1] = 0.51
        self.assertTrue(self.env._out_of_bounds())

    def test_each_obstacle_has_a_timeout(self):
        self.env.step_count = 600
        info = {"is_success": False, "reward_terms": {"terminal": 0.0}}
        with patch.object(RefinedClimbEnv, "step", return_value=(np.zeros(63), 0., False, False, info)):
            _, reward, terminated, truncated, _ = self.env.step(0)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(reward, -5.0)

    def test_action_groups_select_expected_gaits(self):
        for action, command in [(0, "forward"), (4, "left"), (8, "right")]:
            self.env.reset(seed=123)
            _, _, _, _, info = self.env.step(action)
            self.assertEqual(info["command"], command)
        with self.assertRaises(ValueError):
            self.env.step(12)


if __name__ == "__main__":
    unittest.main()
