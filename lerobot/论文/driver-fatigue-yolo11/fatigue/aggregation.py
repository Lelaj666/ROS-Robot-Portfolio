"""Conservative part aggregation inside one manually chosen driver ROI.

This is NOT a face tracker. Conflicting states or excess boxes produce UNKNOWN.
"""
import math
from .config import AggregationConfig
from .types import Detection, Observation, PartState


class StateAggregator:
    def __init__(self, config: AggregationConfig, classes: dict[str, str], confidence: float):
        self.config, self.classes, self.confidence = config, classes, confidence

    @staticmethod
    def _part(states, minimum, maximum):
        if not states:
            return PartState.UNKNOWN, "no_detection"
        if len(states) < minimum or len(states) > maximum:
            return PartState.UNKNOWN, "unexpected_box_count"
        if len(set(states)) != 1:
            return PartState.UNKNOWN, "conflicting_states"
        return states[0], "observed"

    def aggregate(self, detections: list[Detection], frame_shape) -> Observation:
        height, width = frame_shape[:2]
        if width <= 0 or height <= 0:
            raise ValueError("Frame dimensions must be positive")
        roi = self.config.driver_roi
        eye, mouth = [], []
        lookup = {self.classes["open_eye"]: (eye, PartState.OPEN),
                  self.classes["closed_eye"]: (eye, PartState.CLOSED),
                  self.classes["open_mouth"]: (mouth, PartState.OPEN),
                  self.classes["closed_mouth"]: (mouth, PartState.CLOSED)}
        for det in detections:
            if det.name not in lookup or not math.isfinite(det.confidence) or not self.confidence <= det.confidence <= 1:
                continue
            x1, y1, x2, y2 = det.xyxy
            if not all(math.isfinite(v) for v in det.xyxy) or x1 >= x2 or y1 >= y2:
                continue
            x, y = (x1 + x2) / (2 * width), (y1 + y2) / (2 * height)
            if roi[0] <= x <= roi[2] and roi[1] <= y <= roi[3]:
                states, state = lookup[det.name]
                states.append(state)
        e, er = self._part(eye, self.config.min_eye_detections, self.config.max_eye_detections)
        m, mr = self._part(mouth, 1, self.config.max_mouth_detections)
        return Observation(e, m, er, mr)
