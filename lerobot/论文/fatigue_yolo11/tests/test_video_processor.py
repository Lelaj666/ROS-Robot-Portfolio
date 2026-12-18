"""Timing and integration boundaries that must hold before live capture."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fatigue_analyzer import FatigueAnalyzer, Observation, UNKNOWN, OPEN
from video_processor import SourceClock, VideoProcessor
import yaml


class SourceClockTests(unittest.TestCase):
    def test_uses_source_time_instead_of_processing_speed(self):
        clock = SourceClock(30)
        self.assertEqual(clock.resolve(0, 0), (0, "source_pts", True))
        self.assertEqual(clock.resolve(1, 40), (.04, "source_pts", True))
        self.assertEqual(clock.resolve(2, 100), (.1, "source_pts", True))

    def test_repeated_backward_nan_or_negative_pts_are_unknown(self):
        for invalid in (0, -20, float("nan"), float("inf")):
            clock = SourceClock(30)
            clock.resolve(0, 0)
            stamp, basis, reliable = clock.resolve(1, invalid)
            self.assertFalse(reliable)
            self.assertAlmostEqual(stamp, 1 / 30)
            self.assertIn("observation_unknown", basis)

    def test_fallback_never_moves_backwards_after_large_pts(self):
        clock = SourceClock(30)
        clock.resolve(0, 10000)
        stamp, _, reliable = clock.resolve(1, 1)
        self.assertGreater(stamp, 10)
        self.assertFalse(reliable)

    def test_invalid_fps_rejected(self):
        for fps in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                SourceClock(fps)

    def test_long_time_gap_still_breaks_mouth_continuity(self):
        analyzer = FatigueAnalyzer(yaml.safe_load((ROOT / "configs/fatigue.yaml").read_text()))
        clock = SourceClock(30)
        for i, pts in enumerate((0, 5000)):
            stamp, _, _ = clock.resolve(i, pts)
            result = analyzer.update(Observation(stamp, i, OPEN, OPEN, OPEN))
        self.assertEqual(result["mouth_open_s"], 0)
        self.assertEqual(result["yawn_count"], 0)

    def test_unknown_fallback_breaks_opening_without_combining_time(self):
        analyzer = FatigueAnalyzer(yaml.safe_load((ROOT / "configs/fatigue.yaml").read_text()))
        clock = SourceClock(10)
        for i in range(20):
            stamp, _, _ = clock.resolve(i, i * 100)
            result = analyzer.update(Observation(stamp, i, OPEN, OPEN, OPEN))
        self.assertEqual(result["yawn_count"], 0)
        stamp, _, reliable = clock.resolve(20, float("nan"))
        self.assertFalse(reliable)
        analyzer.update(Observation(stamp, 20, UNKNOWN, UNKNOWN, UNKNOWN))
        stamp, _, _ = clock.resolve(21, 2100)
        result = analyzer.update(Observation(stamp, 21, OPEN, OPEN, OPEN))
        self.assertEqual(result["mouth_open_s"], 0)
        self.assertEqual(result["yawn_count"], 0)


class InputTests(unittest.TestCase):
    def test_missing_source_rejected_before_model_load(self):
        processor = VideoProcessor()
        with self.assertRaisesRegex(ValueError, "本地视频"):
            processor.process(ROOT / "tests/nonexistent.mp4")

    def test_negative_limit_rejected_before_model_load(self):
        processor = VideoProcessor()
        source = ROOT / "samples/yawdd/YawDD dataset/Dash/Female/1-FemaleNoGlasses.avi"
        with self.assertRaisesRegex(ValueError, "max_frames"):
            processor.process(source, max_frames=-1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
