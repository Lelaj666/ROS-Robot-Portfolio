import csv
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

from fatigue.capture import VideoSource, resolve_source
from fatigue.cli import main
from fatigue.config import CaptureConfig, load_config
from fatigue.logging_utils import SessionLogger
from fatigue.pipeline import FatiguePipeline
from fatigue.types import Detection

ROOT = Path(__file__).resolve().parents[1]


class CaptureTests(unittest.TestCase):
    def fake_cv(self, cap):
        return types.SimpleNamespace(VideoCapture=Mock(return_value=cap), CAP_PROP_FPS=5)

    def cap(self, fps=10):
        cap = Mock()
        cap.isOpened.return_value = True
        cap.get.return_value = fps
        cap.read.side_effect = [(True, object()), (True, object()), (False, None)]
        return cap

    def test_file_timestamps_use_video_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.avi"
            path.touch()
            cap = self.cap()
            with patch.dict("sys.modules", {"cv2": self.fake_cv(cap)}):
                with VideoSource(CaptureConfig(str(path)), Path(tmp)) as source:
                    self.assertEqual(source.read().timestamp, 0)
                    self.assertEqual(source.read().timestamp, 0.1)
                    self.assertIsNone(source.read())
            cap.release.assert_called_once()

    def test_live_timestamps_and_disconnect(self):
        cap = self.cap()
        with patch.dict("sys.modules", {"cv2": self.fake_cv(cap)}):
            with patch("fatigue.capture.time.monotonic", side_effect=[100, 100.3]):
                with VideoSource(CaptureConfig(0), ROOT) as source:
                    self.assertEqual(source.read().timestamp, 0)
                    self.assertAlmostEqual(source.read().timestamp, 0.3)
                    with self.assertRaises(RuntimeError):
                        source.read()
        cap.release.assert_called_once()

    def test_invalid_video_fps_releases_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.avi"
            path.touch()
            cap = self.cap(0)
            with patch.dict("sys.modules", {"cv2": self.fake_cv(cap)}):
                with self.assertRaises(ValueError):
                    VideoSource(CaptureConfig(str(path)), ROOT)
            cap.release.assert_called_once()

    def test_source_resolution(self):
        self.assertEqual(resolve_source(0, ROOT), (0, True))
        self.assertEqual(resolve_source("rtsp://example/stream", ROOT)[1], True)
        with self.assertRaises(FileNotFoundError):
            resolve_source("no-such-video.mp4", ROOT)


class OutputAndCliTests(unittest.TestCase):
    def test_csv_json_and_snapshot(self):
        cfg = load_config(ROOT / "config.json")
        with tempfile.TemporaryDirectory() as tmp:
            cfg = replace(cfg, output=replace(cfg.output, directory=tmp))
            pipeline = FatiguePipeline(cfg)
            with SessionLogger(cfg, {"synthetic": True}) as logger:
                for i in range(2):
                    result = pipeline.analyze([Detection("open_eye", 0.99, (1, 1, 20, 20))], (100, 100, 3), i / 10)
                    logger.record(i, result)
                directory = logger.directory
            with (directory / "metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[0]["eye"], "open")
            self.assertEqual(rows[0]["perclos"], "")
            self.assertEqual(rows[-1]["state"], "insufficient_data")
            events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
            self.assertEqual(len(events), 1)
            self.assertTrue(events[0]["state_changed"])
            self.assertEqual(json.loads((directory / "config.snapshot.json").read_text())["output"]["directory"], tmp)

    def test_cli_modes_do_not_need_hardware_or_ml_packages(self):
        with patch.dict("sys.modules", {"ultralytics": None, "cv2": None}):
            with patch("sys.stdout"):
                self.assertEqual(main(["--check-config"]), 0)
                self.assertEqual(main(["--smoke"]), 0)
            with patch("sys.stderr"):
                self.assertEqual(main(["--weights", "missing-do-not-download.pt", "--check-model"]), 1)


if __name__ == "__main__":
    unittest.main()
