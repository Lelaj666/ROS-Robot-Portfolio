"""Camera/stream wall clock; constant-frame-rate files use frame index / FPS."""
from dataclasses import dataclass
import math
from pathlib import Path
import time
from .config import CaptureConfig


@dataclass(frozen=True)
class CapturedFrame:
    index: int
    timestamp: float
    image: object


def resolve_source(source, base_dir: Path):
    if type(source) is int:
        return source, True
    if source.lower().startswith(("rtsp://", "http://", "https://")):
        return source, True
    path = Path(source).expanduser()
    path = (path if path.is_absolute() else base_dir / path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}; use integer 0 for the first camera")
    return str(path), False


class VideoSource:
    def __init__(self, config: CaptureConfig, base_dir: Path):
        self.source, self.is_live = resolve_source(config.source, base_dir)
        import cv2
        self.cv2 = cv2
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError("Cannot open capture source. Check path/camera permissions/device availability.")
        self.fps = config.video_fps_override or self.cap.get(cv2.CAP_PROP_FPS)
        if not self.is_live and (not math.isfinite(self.fps) or self.fps <= 0):
            self.close()
            raise ValueError("Video reports invalid FPS; set capture.video_fps_override")
        self.index = 0
        self.clock_start = None
        self.last_time = None

    def read(self) -> CapturedFrame | None:
        ok, frame = self.cap.read()
        if not ok or frame is None:
            if self.is_live:
                raise RuntimeError("Camera/stream stopped returning frames")
            return None
        if self.is_live:
            now = time.monotonic()
            if self.clock_start is None:
                self.clock_start = now
            timestamp = now - self.clock_start
            if self.last_time is not None:
                timestamp = max(timestamp, self.last_time + 1e-9)
        else:
            timestamp = self.index / self.fps
        packet = CapturedFrame(self.index, timestamp, frame)
        self.index += 1
        self.last_time = timestamp
        return packet

    def close(self):
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
