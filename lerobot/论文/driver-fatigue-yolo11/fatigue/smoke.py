"""Deterministic synthetic detections; no model, camera or third-party packages."""
from .pipeline import FatiguePipeline
from .types import Detection, FatigueState as F


def run_smoke(config):
    pipeline = FatiguePipeline(config)
    states = set()
    blink_seen = yawn_seen = False
    # Default config: 12s open, one 0.2s blink, 3s closure, one 2s mouth episode,
    # then missing detections. This is an algorithm demo, never real model output.
    for i in range(220):
        t = i / 10
        eye = "closed_eye" if 12 <= t < 12.2 or 13 <= t < 16 else "open_eye"
        mouth = "open_mouth" if 17 <= t < 19 else "closed_mouth"
        detections = [] if t >= 21 else [
            Detection(config.model.classes[eye], 0.99, (20, 20, 45, 40)),
            Detection(config.model.classes[mouth], 0.99, (20, 60, 45, 80)),
        ]
        result = pipeline.analyze(detections, (100, 100, 3), t)
        states.add(result.decision.state)
        blink_seen |= result.metrics.blink_event
        yawn_seen |= result.metrics.yawn_event
    # Configurations may intentionally use different thresholds/ROI, so report
    # the observed outcome; the fixed-default regression tests assert the details.
    return {"frames": 220, "states": sorted(s.value for s in states),
            "blink_seen": blink_seen, "yawn_like_event_seen": yawn_seen,
            "unknown_at_end": result.decision.state == F.INSUFFICIENT}
