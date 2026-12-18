"""OpenCV overlays kept separate from decisions and metrics."""
from .types import FatigueState as F

COLORS = {F.NORMAL: (70, 210, 70), F.WARNING: (0, 190, 255),
          F.SEVERE: (50, 50, 255), F.INSUFFICIENT: (170, 170, 170)}


def draw_overlay(frame, result, roi):
    import cv2
    out = frame.copy()
    h, w = out.shape[:2]
    color = COLORS[result.decision.state]
    cv2.rectangle(out, (int(roi[0] * w), int(roi[1] * h)),
                  (int(roi[2] * w) - 1, int(roi[3] * h) - 1), (255, 190, 40), 2)
    for det in result.detections:
        x1, y1, x2, y2 = map(int, det.xyxy)
        cv2.rectangle(out, (x1, y1), (x2, y2), (190, 140, 80), 1)
        cv2.putText(out, f"{det.name} {det.confidence:.2f}", (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 220, 160), 1)
    m = result.metrics
    p = "N/A" if m.perclos is None else f"{100 * m.perclos:.1f}%"
    lines = [f"STATE: {result.decision.state.value}",
             f"Eye: {m.eye.value} / Mouth: {m.mouth.value}",
             f"Closed: {m.continuous_eye_closed:.2f}s  Mouth open: {m.continuous_mouth_open:.2f}s",
             f"PERCLOS*: {p}  Valid: {m.valid_eye_seconds:.1f}s  Coverage: {100*m.eye_coverage:.0f}%",
             f"Window events: blink={m.blink_count}  yawn-like={m.yawn_count}",
             f"t={m.timestamp:.2f}s  Academic prototype | Q: quit"]
    # Scale to small input frames while keeping text within the image.
    scale = min(0.6, w / 1150, h / 350)
    spacing = max(12, int(34 * scale))
    panel_height = min(h, spacing * len(lines) + 10)
    panel = out[:panel_height].copy()
    cv2.rectangle(panel, (0, 0), (w, panel_height), (10, 10, 10), -1)
    out[:panel_height] = cv2.addWeighted(out[:panel_height], 0.2, panel, 0.8, 0)
    for i, line in enumerate(lines):
        cv2.putText(out, line, (5, spacing * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color if i == 0 else (240, 240, 240), 1, cv2.LINE_AA)
    return out


class AnnotatedVideo:
    def __init__(self, path, fps):
        self.path, self.fps, self.writer, self.size = path, fps, None, None

    def write(self, frame):
        import cv2
        size = (frame.shape[1], frame.shape[0])
        if self.writer is None:
            self.size = size
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, size)
            if not self.writer.isOpened():
                self.close()
                raise RuntimeError("Cannot create MP4 output; check available codecs and output permissions")
        if size != self.size:
            raise ValueError("Frame resolution changed during capture")
        self.writer.write(frame)

    def close(self):
        if self.writer is not None:
            self.writer.release()
