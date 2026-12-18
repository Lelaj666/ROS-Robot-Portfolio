import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from fatigue.aggregation import StateAggregator
from fatigue.config import AggregationConfig, ModelConfig, load_config
from fatigue.detector import YOLODetector, validate_model_names
from fatigue.types import Detection, PartState as S

ROOT = Path(__file__).resolve().parents[1]


class ConfigTests(unittest.TestCase):
    def test_shipped_config(self):
        cfg = load_config(ROOT / "config.json")
        self.assertEqual(cfg.resolve("weights/best.pt"), ROOT / "weights" / "best.pt")

    def test_invalid_configurations(self):
        invalid = [
            {"unknown": {}}, {"model": {"typo": 1}},
            {"model": {"confidence": 1.1}}, {"model": {"confidence": True}},
            {"model": {"image_size": 640.5}}, {"model": {"classes": {"open_eye": "eye"}}},
            {"model": {"classes": dict.fromkeys(ModelConfig().classes, "same")}},
            {"capture": {"source": -1}}, {"capture": {"source": False}},
            {"capture": {"video_fps_override": 0}},
            {"metrics": {"window_seconds": float("nan")}},
            {"metrics": {"blink_min_seconds": 2}},
            {"aggregation": {"driver_roi": [0.5, 0, 0.2, 1]}},
            {"aggregation": {"min_eye_detections": 3}},
            {"fatigue": {"closure_warning_seconds": 3}},
            {"fatigue": {"perclos_warning": 0.9}},
            {"fatigue": {"min_valid_eye_seconds": 100}},
            {"output": {"display": "false"}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            for raw in invalid:
                with self.subTest(raw=raw):
                    path.write_text(json.dumps(raw), encoding="utf-8-sig")
                    with self.assertRaises(ValueError):
                        load_config(path)

    def test_defaults_and_bom(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text("{}", encoding="utf-8-sig")
            self.assertEqual(load_config(path).model.classes, ModelConfig().classes)


class AggregationTests(unittest.TestCase):
    def setUp(self):
        self.agg = StateAggregator(AggregationConfig(), ModelConfig().classes, 0.35)

    def detect(self, *names):
        return self.agg.aggregate([Detection(n, 0.9, (10, 10, 20, 20)) for n in names], (100, 100, 3))

    def test_missing_and_conflicting_are_unknown(self):
        self.assertEqual(self.detect().eye, S.UNKNOWN)
        self.assertEqual(self.detect("open_eye", "closed_eye").eye, S.UNKNOWN)
        self.assertEqual(self.detect("open_mouth", "closed_mouth").mouth, S.UNKNOWN)

    def test_eye_consensus_and_excess_boxes(self):
        self.assertEqual(self.detect("closed_eye", "closed_eye").eye, S.CLOSED)
        self.assertEqual(self.detect("open_eye", "open_eye", "open_eye").eye, S.UNKNOWN)
        self.assertEqual(self.detect("open_eye").eye, S.OPEN)

    def test_low_confidence_unknown_labels_and_invalid_boxes(self):
        ds = [Detection("open_eye", 0.1, (1, 1, 20, 20)),
              Detection("person", 0.99, (1, 1, 20, 20)),
              Detection("closed_eye", 0.9, (30, 10, 20, 20)),
              Detection("closed_eye", float("nan"), (1, 1, 20, 20))]
        self.assertEqual(self.agg.aggregate(ds, (100, 100, 3)).eye, S.UNKNOWN)

    def test_roi_filters_other_person_and_required_two_eyes(self):
        self.agg = StateAggregator(AggregationConfig(driver_roi=(0, 0, 0.5, 1), min_eye_detections=2),
                                   ModelConfig().classes, 0.35)
        ds = [Detection("open_eye", 0.9, (10, 10, 20, 20)),
              Detection("closed_eye", 0.9, (70, 10, 80, 20))]
        self.assertEqual(self.agg.aggregate(ds, (100, 100, 3)).eye, S.UNKNOWN)
        ds.append(Detection("open_eye", 0.9, (30, 10, 40, 20)))
        self.assertEqual(self.agg.aggregate(ds, (100, 100, 3)).eye, S.OPEN)

    def test_configured_aliases(self):
        mapping = {key: key.upper() for key in ModelConfig().classes}
        agg = StateAggregator(AggregationConfig(), mapping, 0.35)
        result = agg.aggregate([Detection("OPEN_EYE", 0.9, (1, 1, 20, 20))], (100, 100, 3))
        self.assertEqual(result.eye, S.OPEN)


class DetectorTests(unittest.TestCase):
    def test_names_are_not_assumed_to_have_fixed_ids(self):
        names = {0: "closed_mouth", 1: "open_eye", 2: "closed_eye", 3: "open_mouth"}
        self.assertEqual(validate_model_names(names, ModelConfig().classes)[0], "closed_mouth")

    def test_wrong_class_names_fail(self):
        for names in (["person", "car"], ["open_eye"] * 4,
                      {1: "open_eye", 2: "closed_eye", 3: "open_mouth", 4: "closed_mouth"}):
            with self.subTest(names=names), self.assertRaises(ValueError):
                validate_model_names(names, ModelConfig().classes)

    def test_missing_weights_do_not_import_or_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict("sys.modules", {"ultralytics": None}):
                with self.assertRaises(FileNotFoundError):
                    YOLODetector(ModelConfig(), Path(tmp) / "best.pt")

    def test_inference_adapter_with_fake_ultralytics_result(self):
        class Tensor:
            def __init__(self, values):
                self.values = values
            def cpu(self):
                return self
            def tolist(self):
                return self.values
        boxes = types.SimpleNamespace(xyxy=Tensor([[1, 2, 3, 4]]), conf=Tensor([0.9]), cls=Tensor([2]))
        fake_model = types.SimpleNamespace(task="detect", names=list(ModelConfig().classes),
                                           predict=lambda **kwargs: [types.SimpleNamespace(boxes=boxes)])
        factory = unittest.mock.Mock(return_value=fake_model)
        with tempfile.TemporaryDirectory() as tmp:
            # Temporary empty path is only a mocked loader fixture, never a delivered model.
            path = Path(tmp) / "fixture.pt"
            path.touch()
            with patch.dict("sys.modules", {"ultralytics": types.SimpleNamespace(YOLO=factory)}):
                detector = YOLODetector(ModelConfig(), path)
                result = detector.infer(object())
                self.assertEqual(result[0].name, "open_mouth")
                self.assertEqual(result[0].xyxy, (1.0, 2.0, 3.0, 4.0))
                fake_model.task = "classify"
                with self.assertRaises(ValueError):
                    YOLODetector(ModelConfig(), path)


if __name__ == "__main__":
    unittest.main()
