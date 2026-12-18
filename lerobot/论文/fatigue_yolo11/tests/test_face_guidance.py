"""Regression cases for a clothing false positive, state conflicts and lost faces."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from face_guidance import DriverFaceGuidance, filter_candidates

CONFIG = yaml.safe_load((ROOT / "configs/inference.face_guided.yaml").read_text())
OPTIONS = CONFIG["face_guidance"]
# Actual YuNet output from source frame 1170, the reported collar false positive.
FACE = {"xyxy": [246.6968, 131.1757, 381.5328, 323.6066],
        "landmarks": {"right_eye": [279.5135, 210.1300], "left_eye": [343.7081, 203.9781],
                      "nose": [315.2230, 248.5040], "right_mouth_corner": [291.4986, 277.5034],
                      "left_mouth_corner": [346.8334, 273.0095]}}
NAMES = ["closed_eye", "closed_mouth", "open_eye", "open_mouth"]


def detection(class_id, confidence, box):
    return {"class_id": class_id, "class_name": NAMES[class_id],
            "confidence": confidence, "xyxy": box}


class GeometryTests(unittest.TestCase):
    def test_collar_false_positive_removed_but_lower_confidence_real_mouth_kept(self):
        raw = [detection(3, .691369, [85.3423, 281.7953, 212.2745, 374.1026]),
               detection(1, .572519, [273.0573, 261.2715, 348.2370, 301.6282])]
        accepted, decisions, slots = filter_candidates(raw, FACE, OPTIONS)
        self.assertEqual([d["class_name"] for d in accepted], ["closed_mouth"])
        self.assertEqual(decisions[0]["reason"], "outside_driver_face")
        self.assertEqual(slots["mouth"], "closed_mouth")
        self.assertAlmostEqual(accepted[0]["confidence"], .572519)

    def test_open_closed_conflict_becomes_unknown(self):
        box = [273, 261, 348, 302]
        accepted, decisions, slots = filter_candidates(
            [detection(3, .80, box), detection(1, .75, box)], FACE, OPTIONS)
        self.assertEqual(accepted, [])
        self.assertEqual(slots["mouth"], "UNKNOWN")
        self.assertTrue(all(d["reason"] == "ambiguous_open_closed_state" for d in decisions))

    def test_one_mouth_slot_after_duplicate_and_weaker_class_candidates(self):
        box = [273, 261, 348, 302]
        accepted, decisions, slots = filter_candidates(
            [detection(3, .92, box), detection(3, .85, box), detection(1, .60, box)], FACE, OPTIONS)
        self.assertEqual(len(accepted), 1)
        self.assertEqual(slots["mouth"], "open_mouth")
        self.assertEqual(sum(d["decision"] == "rejected" for d in decisions), 2)

    def test_two_eye_slots_are_kept_separately(self):
        accepted, _, slots = filter_candidates(
            [detection(2, .82, [250, 188, 303, 221]),
             detection(2, .78, [319, 188, 379, 222])], FACE, OPTIONS)
        self.assertEqual(len(accepted), 2)
        self.assertEqual(slots["image_left_eye"], "open_eye")
        self.assertEqual(slots["image_right_eye"], "open_eye")
        self.assertEqual(slots["mouth"], "UNKNOWN")

    def test_eye_class_at_mouth_location_is_rejected(self):
        accepted, decisions, _ = filter_candidates(
            [detection(2, .95, [273, 261, 348, 302])], FACE, OPTIONS)
        self.assertEqual(accepted, [])
        self.assertEqual(decisions[0]["reason"], "not_near_eye_landmark")

    def test_no_candidate_does_not_imply_closed_eyes(self):
        accepted, _, slots = filter_candidates([], FACE, OPTIONS)
        self.assertEqual(accepted, [])
        self.assertEqual(set(slots.values()), {"UNKNOWN"})


class FaceLocalizationTests(unittest.TestCase):
    def new_detector(self):
        return DriverFaceGuidance(deepcopy(OPTIONS), ROOT / OPTIONS["model"])

    def test_actual_face_then_actual_blank_does_not_reuse_stale_roi(self):
        guide = self.new_detector()
        source = cv2.imread(str(ROOT / "samples/yawdd/source_inspect_0.jpg"))
        self.assertIsNotNone(source)
        first = guide.locate(source)
        self.assertEqual(first["status"], "FOUND")
        lost = guide.locate(np.zeros_like(source))
        self.assertEqual(lost["status"], "UNKNOWN")
        self.assertIsNone(lost["roi_xyxy"])
        self.assertIsNone(lost["selected_face"])
        self.assertEqual(set(lost["slots"].values()), {"UNKNOWN"})

    def test_face_model_hash_is_checked(self):
        options = deepcopy(OPTIONS)
        options["expected_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            DriverFaceGuidance(options, ROOT / OPTIONS["model"])

    def test_spatial_track_does_not_jump_to_distant_passenger(self):
        guide = self.new_detector()
        guide.previous_box = [150, 100, 250, 250]
        # Inject a second face at a distant but allowed image position.
        row = np.array([[400, 100, 100, 150, 425, 150, 475, 150, 450, 180,
                         430, 210, 470, 210, .95]], dtype=np.float32)
        class DistantFace:
            def setInputSize(self, size):
                pass
            def detect(self, frame):
                return 1, row
        guide.detector = DistantFace()
        record = guide.locate(np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertEqual(record["status"], "UNKNOWN")
        self.assertEqual(record["reason"], "driver_spatial_association_lost")
        self.assertIsNone(record["roi_xyxy"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
