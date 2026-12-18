from dataclasses import replace
from pathlib import Path
import unittest

from fatigue.config import FatigueConfig, MetricsConfig, load_config
from fatigue.metrics import MetricsEngine
from fatigue.smoke import run_smoke
from fatigue.state import FatigueLogic
from fatigue.types import FatigueState as F, Metrics, Observation, PartState as S


def obs(eye=S.OPEN, mouth=S.CLOSED):
    return Observation(eye, mouth)


class MetricsTests(unittest.TestCase):
    def test_time_weighted_perclos_and_clipped_window(self):
        engine = MetricsEngine(MetricsConfig(window_seconds=2, max_sample_gap_seconds=2))
        engine.update(0, obs(S.OPEN))
        engine.update(0.5, obs(S.CLOSED))
        engine.update(1.5, obs(S.CLOSED))
        result = engine.update(2.5, obs(S.OPEN))
        # Window (0.5,2.5]: both seconds belong to the previous closed state.
        self.assertAlmostEqual(result.valid_eye_seconds, 2)
        self.assertAlmostEqual(result.perclos, 1)
        result = engine.update(3, obs(S.OPEN))
        self.assertAlmostEqual(result.perclos, 0.75)

    def test_unknown_never_fills_eye_time_or_creates_blink(self):
        engine = MetricsEngine(MetricsConfig())
        for t, state in [(0, S.OPEN), (0.1, S.CLOSED), (0.2, S.UNKNOWN), (0.3, S.OPEN)]:
            result = engine.update(t, obs(state))
        self.assertAlmostEqual(result.valid_eye_seconds, 0.1)
        self.assertAlmostEqual(result.perclos, 0)
        self.assertEqual(result.blink_count, 0)
        self.assertEqual(result.continuous_eye_closed, 0)

    def test_blink_requires_full_open_closed_open_cycle(self):
        engine = MetricsEngine(MetricsConfig())
        for t, state in [(0, S.CLOSED), (0.2, S.OPEN), (0.3, S.CLOSED), (0.5, S.OPEN)]:
            result = engine.update(t, obs(state))
        self.assertEqual(result.blink_count, 1)
        self.assertTrue(result.blink_event)
        self.assertFalse(engine.update(0.6, obs()).blink_event)

    def test_long_closure_is_not_blink(self):
        engine = MetricsEngine(MetricsConfig())
        engine.update(0, obs())
        for i in range(1, 16):
            result = engine.update(i / 10, obs(S.CLOSED))
        self.assertAlmostEqual(result.continuous_eye_closed, 1.4)
        self.assertEqual(engine.update(1.6, obs()).blink_count, 0)

    def test_blink_min_boundary_tolerates_float_subtraction(self):
        engine = MetricsEngine(MetricsConfig())
        engine.update(0, obs())
        engine.update(0.1, obs(S.CLOSED))
        self.assertEqual(engine.update(0.18, obs()).blink_count, 1)

    def test_large_gap_resets_continuity_and_excludes_interval(self):
        engine = MetricsEngine(MetricsConfig())
        engine.update(0, obs())
        engine.update(0.1, obs(S.CLOSED))
        result = engine.update(3, obs(S.CLOSED))
        self.assertEqual(result.continuous_eye_closed, 0)
        self.assertTrue(result.sample_gap)
        self.assertAlmostEqual(result.valid_eye_seconds, 0.1)
        self.assertEqual(engine.update(3.2, obs()).blink_count, 0)

    def test_one_yawn_per_episode_and_unknown_does_not_rearm(self):
        engine = MetricsEngine(MetricsConfig(yawn_min_seconds=1))
        for i in range(31):
            result = engine.update(i / 10, obs(mouth=S.OPEN))
        self.assertEqual(result.yawn_count, 1)
        engine.update(3.1, obs(mouth=S.UNKNOWN))
        for i in range(32, 45):
            result = engine.update(i / 10, obs(mouth=S.OPEN))
        self.assertEqual(result.yawn_count, 1)
        engine.update(4.5, obs(mouth=S.CLOSED))
        for i in range(46, 60):
            result = engine.update(i / 10, obs(mouth=S.OPEN))
        self.assertEqual(result.yawn_count, 2)

    def test_expired_events_and_all_unknown(self):
        engine = MetricsEngine(MetricsConfig(window_seconds=1))
        for t, state in [(0, S.OPEN), (0.1, S.CLOSED), (0.3, S.OPEN)]:
            result = engine.update(t, obs(state))
        self.assertEqual(result.blink_count, 1)
        result = engine.update(2, obs(S.UNKNOWN))
        self.assertEqual(result.blink_count, 0)
        self.assertIsNone(result.perclos)
        self.assertEqual(result.eye_coverage, 0)

    def test_timestamps_must_increase(self):
        engine = MetricsEngine(MetricsConfig())
        engine.update(1, obs())
        for t in [1, 0.5, -1, float("nan"), float("inf")]:
            with self.subTest(t=t), self.assertRaises(ValueError):
                engine.update(t, obs())


def good_metrics(t=20, **changes):
    value = Metrics(t, S.OPEN, S.CLOSED, 0, 0, 0.05, 15, 0.9, 20, 2, 0, False, False)
    return replace(value, **changes)


class FatigueStateTests(unittest.TestCase):
    def test_warmup_unknown_and_gap_are_insufficient(self):
        for m in [good_metrics(valid_eye_seconds=2), good_metrics(eye=S.UNKNOWN),
                  good_metrics(eye_coverage=0.1), good_metrics(sample_gap=True)]:
            with self.subTest(m=m):
                self.assertEqual(FatigueLogic(FatigueConfig()).update(m).state, F.INSUFFICIENT)

    def test_closure_can_alert_during_warmup(self):
        for duration, expected in [(1.6, F.WARNING), (2.6, F.SEVERE)]:
            m = good_metrics(eye=S.CLOSED, valid_eye_seconds=2, continuous_eye_closed=duration)
            self.assertEqual(FatigueLogic(FatigueConfig()).update(m).state, expected)

    def test_highest_severity_wins(self):
        m = good_metrics(eye=S.CLOSED, continuous_eye_closed=1.6, perclos=0.5)
        self.assertEqual(FatigueLogic(FatigueConfig()).update(m).state, F.SEVERE)

    def test_recovery_requires_continuous_usable_samples(self):
        logic = FatigueLogic(FatigueConfig(recovery_seconds=2))
        self.assertEqual(logic.update(good_metrics(20, perclos=0.5)).state, F.SEVERE)
        self.assertEqual(logic.update(good_metrics(21)).state, F.SEVERE)
        self.assertEqual(logic.update(good_metrics(22.9)).state, F.SEVERE)
        self.assertEqual(logic.update(good_metrics(23)).state, F.NORMAL)

    def test_unknown_interrupts_recovery(self):
        logic = FatigueLogic(FatigueConfig())
        logic.update(good_metrics(20, perclos=0.5))
        logic.update(good_metrics(21))
        self.assertEqual(logic.update(good_metrics(22, eye=S.UNKNOWN)).state, F.INSUFFICIENT)
        self.assertEqual(logic.update(good_metrics(23)).state, F.NORMAL)

    def test_yawn_warning_does_not_require_blink_heuristic(self):
        self.assertEqual(FatigueLogic(FatigueConfig()).update(good_metrics(yawn_count=3)).state, F.WARNING)

    def test_default_synthetic_pipeline(self):
        root = Path(__file__).resolve().parents[1]
        result = run_smoke(load_config(root / "config.json"))
        self.assertEqual(set(result["states"]), {s.value for s in F})
        self.assertTrue(result["blink_seen"])
        self.assertTrue(result["yawn_like_event_seen"])
        self.assertTrue(result["unknown_at_end"])


if __name__ == "__main__":
    unittest.main()
