"""Headless integration tests with the actual XML, gait and saved CPU policies."""

import contextlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from midori_assistant.__main__ import main
from midori_assistant.arena import Arena, MAX_LEG, STOP_MARGIN, Wall
from midori_assistant.camera_course import CameraCourseEnv
from midori_assistant.intents import parse_command
from midori_assistant.perception import VisionError
from midori_assistant.simulation import POLICIES, Simulation


class RoutingTests(unittest.TestCase):
    def test_command_vocabulary(self):
        self.assertEqual(parse_command("Hey Midori, please go to checkpoint Bravo!"), "go_b")
        self.assertEqual(parse_command("Emergency stop."), "stop")
        for text in ("do not move forward", "go to A then turn", "restart", "go to E", "reset", ""):
            self.assertEqual(parse_command(text), "unknown")

    def test_nontrivial_route_and_no_corner_cutting(self):
        arena = Arena.load(ROOT / "examples/patrol.json")
        start = (0., 0.)
        self.assertFalse(arena.clear(start, arena.goals["a"]))
        points = [start, *arena.plan(start, arena.goals["a"])]
        self.assertEqual(points[-1], arena.goals["a"])
        for a, b in zip(points, points[1:]):
            self.assertTrue(arena.clear(a, b))
            self.assertTrue(arena.clear(b, a))
            self.assertLessEqual(math.dist(a, b), MAX_LEG)
        self.assertGreater(len(arena.plan(arena.goals["c"], arena.goals["d"])), 1)

    def test_finite_segment_intersection_and_blocked_route(self):
        wall = Wall(0.5, 0., 0.125, 3.)
        self.assertFalse(wall.blocks((0., 0.), (0.2, 0.), 0.1))
        self.assertTrue(wall.blocks((0., 0.), (0.4375, 0.), 0.))
        arena = Arena({"a": (1., 0.)}, (wall,))
        with self.assertRaisesRegex(ValueError, "No route"):
            arena.plan((0., 0.), arena.goals["a"])

    def test_invalid_maps(self):
        valid = {"goals": {"a": [0.85, 0.2]}, "walls": []}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "map.json"
            for override in ({"walls": [[0, 0, 0.3, 0.4]]}, {"goals": {"b": [0, math.nan]}},
                             {"walls": [[0, 1, -0.2, 1]]}, {"goals": {"e": [1, 0]}},
                             {"walls": [[1, 0, 2, 0.1]]}, {"goals": {}}, {"wall": []}):
                path.write_text(json.dumps(valid | override), encoding="utf-8")
                with self.subTest(override=override), self.assertRaises(ValueError):
                    Arena.load(path)


class SimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def make_sim(self, **kwargs):
        sim = Simulation("arena", True, 32000, POLICIES, **kwargs)
        self.addCleanup(sim.close)
        return sim

    def test_real_policy_detours_then_waves_in_same_world(self):
        arena = Arena.load(ROOT / "examples/patrol.json")
        sim = self.make_sim(arena=arena)
        touched = []
        for task in ("go_a", "wave"):
            before = sim.env.data.time
            sim.start(task)
            while sim.active:
                _, _, done, info = sim.step()
                if "waypoint" in info:
                    self.assertFalse(done or info["is_success"])
                    touched.append(info["waypoint"])
                self.assertGreater(min(w.distance(sim.position) for w in arena.walls), STOP_MARGIN)
            self.assertTrue(info["is_success"])
            self.assertGreater(sim.env.data.time, before)
        self.assertGreaterEqual(len(touched), 2)
        self.assertGreaterEqual(info["wave_amplitude_deg"], 25)
        self.assertIs(sim.wave.data, sim.env.data)

    def test_failure_cancels_pending_batch_and_returns_nonzero(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            code = main(["--headless", "--offline", "--fast", "--log-dir", folder,
                         "--command", "go to Z", "--command", "forward"])
            events = [json.loads(line) for line in (Path(folder) / "events.jsonl").read_text().splitlines()]
            self.assertEqual(code, 1)
            self.assertEqual([row["event"] for row in events], ["session", "input", "command_error"])

    def test_stop_cancels_and_invalid_replacement_leaves_robot_idle(self):
        sim = self.make_sim()
        sim.start("forward")
        sim.step()
        sim.stop()
        clock = sim.env.data.time
        with self.assertRaises(RuntimeError):
            sim.step()
        sim.start("backward")
        with self.assertRaises(ValueError):
            sim.start("go_bad")
        self.assertIsNone(sim.active)
        self.assertEqual(sim.env.data.time, clock)

    def test_command_progress_is_not_reported_as_finished_success(self):
        sim = self.make_sim()
        sim.start("forward")
        _, _, done, info = sim.step()
        self.assertFalse(done or info["is_success"])
        while sim.active:
            _, _, done, info = sim.step()
        self.assertTrue(done and info["is_success"])
        sim.start("wave")
        _, _, done, info = sim.step()
        self.assertFalse(done or info["is_success"])

    def test_invalid_actions_and_states_halt_until_reset(self):
        sim = self.make_sim()
        sim.models["navigation"] = Mock()
        sim.models["navigation"].predict.return_value = (np.array(1.5), None)
        sim.start("go_a")
        with self.assertRaises(ValueError):
            sim.step()
        with self.assertRaises(ValueError):
            sim.start("forward")
        sim.reset()
        sim.start("left")
        sim.env.data.qvel[0] = np.nan
        with self.assertRaisesRegex(RuntimeError, "Non-finite"):
            sim.step()
        self.assertIsNone(sim.active)
        self.assertEqual(sim.env.data.time, 0)

    def test_clearance_guard_stops_even_manual_control(self):
        sim = self.make_sim(arena=Arena.load(ROOT / "examples/patrol.json"))
        sim.start("forward")
        sim.env.data.qpos[0] = 0.25
        with self.assertRaisesRegex(RuntimeError, "clearance"):
            sim.step()
        self.assertTrue(sim.requires_reset)
        self.assertIsNone(sim.active)

    def test_conditioned_policy_shares_gate_sample_and_failed_reset_stays_stopped(self):
        vision = Mock()
        vision.scores.return_value = {"blocked": 0.95, "low_barrier": 0.04, "clear": 0.01}
        with patch.object(CameraCourseEnv, "capture", return_value=None):
            sim = Simulation("course", True, 123, POLICIES, course_vision=vision)
            self.addCleanup(sim.close)
            self.assertEqual(sim.observation.shape, (67,))
            for i in range(5):
                self.assertEqual(sim.env.classify_latest()[0], "blocked")
                sim.env.step(0)
            self.assertEqual(vision.scores.call_count, 2)
            vision.scores.side_effect = OSError("sensor disconnected")
            with self.assertRaises(VisionError):
                sim.reset()
            with self.assertRaisesRegex(ValueError, "reset"):
                sim.start("cross")
            with self.assertRaises(VisionError):
                sim.env.classify_latest()


if __name__ == "__main__":
    unittest.main()
