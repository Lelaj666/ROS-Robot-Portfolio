"""Driver-face localization and auditable eye/mouth candidate filtering.

Only spatial association is used; this module performs no face recognition,
fatigue judgment, eye-duration accumulation or yawn detection.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import math
from pathlib import Path
import time

import cv2
import numpy as np


def box_iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = max(0, a[2] - a[0]) * max(0, a[3] - a[1]) + max(0, b[2] - b[0]) * max(0, b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def inside_fraction(box, boundary):
    area = max(0, box[2] - box[0]) * max(0, box[3] - box[1])
    intersection = max(0, min(box[2], boundary[2]) - max(box[0], boundary[0])) * max(0, min(box[3], boundary[3]) - max(box[1], boundary[1]))
    return intersection / area if area > 0 else 0.0


def eye_recovery_regions(face, width, height, half_span=0.9):
    """Square context crops sized by inter-eye distance, in source coordinates."""
    eyes = sorted([face['landmarks']['right_eye'], face['landmarks']['left_eye']])
    radius = max(1.0, math.dist(*eyes)) * half_span
    return {slot: [max(0, int(x-radius)), max(0, int(y-radius)),
                   min(width, int(x+radius)), min(height, int(y+radius))]
            for slot, (x, y) in zip(('image_left_eye', 'image_right_eye'), eyes)}


def translated_detections(rows, names, offset_x, offset_y, source='face'):
    return [{'class_id': int(r[5]), 'class_name': names[int(r[5])],
             'confidence': float(r[4]),
             'xyxy': [float(r[0])+offset_x, float(r[1])+offset_y,
                      float(r[2])+offset_x, float(r[3])+offset_y],
             'inference_source': source} for r in rows]


def filter_candidates(detections, face, options):
    """Return accepted boxes and a decision for every raw candidate.

    Eye slots are image-left/image-right, so mirrored cameras do not silently
    change the meaning of anatomical left/right. Ambiguous classes stay UNKNOWN.
    """
    decisions = []
    groups = defaultdict(list)
    x1, y1, x2, y2 = face["xyxy"]
    fw, fh = x2 - x1, y2 - y1
    pad = float(options["face_boundary_margin"])
    boundary = [x1 - pad * fw, y1 - pad * fh, x2 + pad * fw, y2 + pad * fh]
    landmarks = face["landmarks"]
    eyes = sorted([landmarks["right_eye"], landmarks["left_eye"]], key=lambda p: p[0])
    eye_distance = max(1.0, math.dist(*eyes))
    mouth = [(landmarks["right_mouth_corner"][i] + landmarks["left_mouth_corner"][i]) / 2 for i in (0, 1)]
    for index, detection in enumerate(detections):
        decision = {**detection, "candidate_id": index, "decision": "rejected", "reason": "", "slot": None}
        decisions.append(decision)
        box = detection["xyxy"]
        if not all(math.isfinite(v) for v in box) or box[2] <= box[0] or box[3] <= box[1]:
            decision["reason"] = "invalid_box"
            continue
        center = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]
        if (not boundary[0] <= center[0] <= boundary[2]
                or not boundary[1] <= center[1] <= boundary[3]
                or inside_fraction(box, boundary) < float(options["minimum_inside_fraction"])):
            decision["reason"] = "outside_driver_face"
            continue
        normalized_y = (center[1] - y1) / fh
        if detection["class_name"] in ("open_eye", "closed_eye"):
            distances = [math.dist(center, p) / eye_distance for p in eyes]
            side = int(np.argmin(distances))
            low, high = options["eye_center_y_range"]
            if not low <= normalized_y <= high or distances[side] > float(options["eye_anchor_distance"]):
                decision["reason"] = "not_near_eye_landmark"
                continue
            slot = "image_left_eye" if side == 0 else "image_right_eye"
        elif detection["class_name"] in ("open_mouth", "closed_mouth"):
            low, high = options["mouth_center_y_range"]
            if not low <= normalized_y <= high or math.dist(center, mouth) / eye_distance > float(options["mouth_anchor_distance"]):
                decision["reason"] = "not_near_mouth_landmark"
                continue
            slot = "mouth"
        else:
            decision["reason"] = "unexpected_class"
            continue
        decision["slot"] = slot
        groups[slot].append(decision)
    slots = {slot: "UNKNOWN" for slot in ("image_left_eye", "image_right_eye", "mouth")}
    accepted = []
    for slot, candidates in groups.items():
        candidates.sort(key=lambda c: c["confidence"], reverse=True)
        best = candidates[0]
        opposite = next((c for c in candidates if c["class_id"] != best["class_id"]), None)
        if opposite and best["confidence"] - opposite["confidence"] < float(options["state_confidence_margin"]):
            for candidate in candidates:
                candidate["reason"] = "ambiguous_open_closed_state"
            continue
        best.update(decision="accepted", reason="selected_for_landmark_slot")
        accepted.append({key: best[key] for key in ("class_id", "class_name", "confidence", "xyxy", "candidate_id", "slot")})
        slots[slot] = best["class_name"]
        for candidate in candidates[1:]:
            candidate["reason"] = "duplicate_or_weaker_slot_candidate"
    return accepted, decisions, slots


class YuNetDetector:
    """Byte-driven replica of cv2.FaceDetectorYN (same OpenCV post-processing).

    cv2.FaceDetectorYN.create reads its ONNX file with a narrow fopen, which
    fails on Windows when the project path contains non-ASCII characters.
    cv2.dnn.readNetFromONNX accepts in-memory bytes, so this class reproduces
    OpenCV 4.x modules/objdetect/src/face_detect.cpp exactly and keeps the
    configured model path portable across filesystems.
    """

    DIVISOR = 32
    STRIDES = (8, 16, 32)
    OUTPUT_NAMES = ("cls_8", "cls_16", "cls_32", "obj_8", "obj_16", "obj_32",
                    "bbox_8", "bbox_16", "bbox_32", "kps_8", "kps_16", "kps_32")

    def __init__(self, model_bytes, input_size, score_threshold, nms_threshold, top_k):
        self.net = cv2.dnn.readNetFromONNX(np.frombuffer(model_bytes, dtype=np.uint8))
        if self.net.empty():
            raise ValueError("YuNet model could not be loaded")
        self.score_threshold = float(score_threshold)
        self.nms_threshold = float(nms_threshold)
        self.top_k = int(top_k)
        self.setInputSize(input_size)

    def setInputSize(self, input_size):
        width, height = int(input_size[0]), int(input_size[1])
        self.input_w, self.input_h = width, height
        self.pad_w = ((width - 1) // self.DIVISOR + 1) * self.DIVISOR
        self.pad_h = ((height - 1) // self.DIVISOR + 1) * self.DIVISOR

    def detect(self, image):
        if image.shape[0] != self.input_h or image.shape[1] != self.input_w:
            raise cv2.error(f"FaceDetectorYN input size does not match ({self.input_w}, {self.input_h})")
        padded = cv2.copyMakeBorder(image, 0, self.pad_h - self.input_h, 0,
                                    self.pad_w - self.input_w, cv2.BORDER_CONSTANT, 0)
        blob = cv2.dnn.blobFromImage(padded, 1.0)
        self.net.setInput(blob)
        outs = self.net.forward(list(self.OUTPUT_NAMES))
        faces = []
        for i, stride in enumerate(self.STRIDES):
            cols, rows = self.pad_w // stride, self.pad_h // stride
            cls = np.asarray(outs[i], dtype=np.float32).reshape(-1)
            obj = np.asarray(outs[i + 3], dtype=np.float32).reshape(-1)
            bbox = np.asarray(outs[i + 6], dtype=np.float32).reshape(-1, 4)
            kps = np.asarray(outs[i + 9], dtype=np.float32).reshape(-1, 10)
            for r in range(rows):
                for c in range(cols):
                    idx = r * cols + c
                    cls_score = min(max(float(cls[idx]), 0.0), 1.0)
                    obj_score = min(max(float(obj[idx]), 0.0), 1.0)
                    score = math.sqrt(cls_score * obj_score)
                    if score < self.score_threshold:
                        continue
                    cx = (c + float(bbox[idx, 0])) * stride
                    cy = (r + float(bbox[idx, 1])) * stride
                    w = math.exp(float(bbox[idx, 2])) * stride
                    h = math.exp(float(bbox[idx, 3])) * stride
                    face = [cx - w / 2.0, cy - h / 2.0, w, h]
                    for n in range(5):
                        face.append((float(kps[idx, 2 * n]) + c) * stride)
                        face.append((float(kps[idx, 2 * n + 1]) + r) * stride)
                    face.append(score)
                    faces.append(face)
        result = np.array(faces, dtype=np.float32).reshape(-1, 15) if faces else np.zeros((0, 15), np.float32)
        if len(result) > 1:
            boxes = [[int(v) for v in row[:4]] for row in result]
            scores = result[:, 14].tolist()
            keep = cv2.dnn.NMSBoxes(boxes, scores, self.score_threshold, self.nms_threshold, 1.0, self.top_k)
            if keep is None or len(keep) == 0:
                result = np.zeros((0, 15), np.float32)
            else:
                result = result[np.asarray(keep).reshape(-1)]
        return 1, result


class DriverFaceGuidance:
    def __init__(self, options, model_path):
        self.options = options
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"YuNet model not found: {self.model_path}")
        self.model_hash = hashlib.sha256(self.model_path.read_bytes()).hexdigest()
        if self.model_hash != options["expected_sha256"]:
            raise ValueError("YuNet model SHA-256 does not match configuration")
        self.detector = YuNetDetector(self.model_path.read_bytes(), (320, 320),
                                      float(options["score_threshold"]),
                                      float(options["nms_iou"]), int(options["top_k"]))
        self.previous_box = None

    def locate(self, frame):
        started = time.perf_counter()
        height, width = frame.shape[:2]
        resize_scale = min(1.0, float(self.options["detector_max_side"]) / max(height, width))
        small = cv2.resize(frame, (round(width * resize_scale), round(height * resize_scale))) if resize_scale < 1 else frame
        # x/y scales can differ slightly after rounding the resized dimensions.
        sx, sy = width / small.shape[1], height / small.shape[0]
        self.detector.setInputSize((small.shape[1], small.shape[0]))
        _, faces = self.detector.detect(small)
        candidates = []
        search = self.options["driver_search_region"]
        if faces is not None:
            for row in faces:
                if len(row) != 15 or not np.isfinite(row).all():
                    continue
                x, y, w, h = [float(v) for v in row[:4]]
                box = [x * sx, y * sy, (x + w) * sx, (y + h) * sy]
                cx, cy = (box[0] + box[2]) / (2 * width), (box[1] + box[3]) / (2 * height)
                if (min(w * sx, h * sy) < float(self.options["minimum_face_pixels"])
                        or not search[0] <= cx <= search[2] or not search[1] <= cy <= search[3]):
                    continue
                points = {name: [float(row[offset]) * sx, float(row[offset + 1]) * sy]
                          for name, offset in (("right_eye", 4), ("left_eye", 6), ("nose", 8),
                                               ("right_mouth_corner", 10), ("left_mouth_corner", 12))}
                candidates.append({"xyxy": box, "landmarks": points, "confidence": float(row[14])})
        evidence = {"face_model": "OpenCV YuNet 2023mar", "faces_in_driver_region": candidates,
                    "status": "UNKNOWN", "reason": "no_driver_face", "selected_face": None,
                    "roi_xyxy": None, "raw_detections": [], "candidate_decisions": [],
                    "slots": {s: "UNKNOWN" for s in ("image_left_eye", "image_right_eye", "mouth")}}
        selected = None
        if candidates:
            if self.previous_box is not None:
                ranked = sorted(candidates, key=lambda f: box_iou(f["xyxy"], self.previous_box), reverse=True)
                if box_iou(ranked[0]["xyxy"], self.previous_box) >= float(self.options["minimum_track_iou"]):
                    selected = ranked[0]
                else:
                    evidence["reason"] = "driver_spatial_association_lost"
            else:
                ranked = sorted(candidates, key=lambda f: (f["xyxy"][2] - f["xyxy"][0]) * (f["xyxy"][3] - f["xyxy"][1]), reverse=True)
                area = lambda f: (f["xyxy"][2] - f["xyxy"][0]) * (f["xyxy"][3] - f["xyxy"][1])
                if len(ranked) == 1 or area(ranked[0]) >= float(self.options["initial_face_area_ratio"]) * area(ranked[1]):
                    selected = ranked[0]
                else:
                    evidence["reason"] = "multiple_ambiguous_driver_faces"
        if selected is not None:
            self.previous_box = selected["xyxy"]
            x1, y1, x2, y2 = selected["xyxy"]
            px = (x2 - x1) * float(self.options["crop_padding"])
            py = (y2 - y1) * float(self.options["crop_padding"])
            roi = [max(0, math.floor(x1 - px)), max(0, math.floor(y1 - py)),
                   min(width, math.ceil(x2 + px)), min(height, math.ceil(y2 + py))]
            if roi[2] <= roi[0] or roi[3] <= roi[1]:
                evidence["reason"] = "invalid_face_roi"
            else:
                evidence.update(status="FOUND", reason="driver_face_localized", selected_face=selected, roi_xyxy=roi)
        evidence["face_detection_ms"] = (time.perf_counter() - started) * 1000
        return evidence
