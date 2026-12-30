from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from midori_assistant.perception import VisionError, VisionGate, terrain_probabilities


class GateTests(unittest.TestCase):
    def test_requires_two_distinct_consecutive_samples_and_latches(self):
        gate = VisionGate()
        blocked = lambda: ("blocked", 0.95)
        gate.poll(2.0, blocked)
        self.assertIsNone(gate.poll(2.2, blocked))
        self.assertIsNone(gate.stop_reason)
        gate.poll(3.0, lambda: ("clear", 0.95))
        gate.poll(4.0, blocked)
        self.assertIsNone(gate.stop_reason)
        gate.poll(5.0, blocked)
        self.assertEqual(gate.stop_reason, "vision_stopped")
        self.assertIsNone(gate.poll(10.0, lambda: ("clear", 0.95)))
        self.assertEqual(gate.stop_reason, "vision_stopped")
        gate.reset()
        gate.poll(0.0, blocked)
        self.assertIsNone(gate.stop_reason)

    def test_invalid_reading_stops_instead_of_being_treated_as_clear(self):
        gate = VisionGate()
        result = gate.poll(0.0, lambda: ("blocked", float("nan")))
        self.assertEqual(gate.stop_reason, "vision_error")
        self.assertIn("error", result)

    def test_capture_error_stops(self):
        gate = VisionGate()

        def fail():
            raise RuntimeError("Camera unavailable")

        self.assertEqual(gate.poll(0.0, fail), {"error": "Camera unavailable"})
        self.assertEqual(gate.stop_reason, "vision_error")

    def test_threshold_is_inclusive_and_low_confidence_breaks_streak(self):
        gate = VisionGate(0.85)
        for t, score in enumerate([0.95, 0.849, 0.85, 0.85]):
            gate.poll(t, lambda: ("blocked", score))
            self.assertEqual(gate.stop_reason, "vision_stopped" if t == 3 else None)

    def test_invalid_thresholds(self):
        for threshold in [0, -1, 1.01, float("nan"), True, None]:
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                VisionGate(threshold)

    def test_invalid_samples_latch_until_reset(self):
        for result in [None, ("unknown", 0.9), ("blocked", True), ("clear", "1.0"),
                       ("clear", None), ("clear", -0.1), ("clear", 1.1), ("clear", np.array([1]))]:
            with self.subTest(result=result):
                gate = VisionGate()
                self.assertIn("error", gate.poll(0.0, lambda: result))
                self.assertIsNone(gate.poll(1.0, lambda: ("clear", 1)))
                self.assertEqual(gate.stop_reason, "vision_error")

    def test_invalid_time_cannot_bypass_polling(self):
        for invalid_time in [float("nan"), float("inf"), 0.0]:
            gate = VisionGate()
            gate.poll(1.0, lambda: ("clear", 0.99))
            self.assertIn("error", gate.poll(invalid_time, lambda: ("clear", 0.99)))
            self.assertEqual(gate.stop_reason, "vision_error")

    def test_invalid_distribution_rejected_even_when_top_label_looks_valid(self):
        scores = {"clear": 0.9, "low_barrier": 0.09, "blocked": 0.01}
        for faulty in [None, {"clear": 1}, dict(scores, extra=0), dict(scores, blocked=np.nan),
                       dict(scores, clear=1.00001, blocked=0, low_barrier=0),
                       dict(scores, blocked=-0.01), dict(scores, blocked=0.5)]:
            with self.subTest(scores=faulty), self.assertRaises(VisionError):
                terrain_probabilities(faulty)


if __name__ == "__main__":
    unittest.main()
