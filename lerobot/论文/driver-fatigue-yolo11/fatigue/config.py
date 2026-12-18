"""Strict JSON configuration. Relative paths are relative to the config file."""
from dataclasses import dataclass, field, fields
import json
import math
from pathlib import Path

SEMANTICS = ("open_eye", "closed_eye", "open_mouth", "closed_mouth")


@dataclass(frozen=True)
class ModelConfig:
    weights: str = "weights/best.pt"
    confidence: float = 0.35
    iou: float = 0.45
    image_size: int = 640
    device: str = "cpu"
    classes: dict[str, str] = field(default_factory=lambda: dict(zip(SEMANTICS, SEMANTICS)))


@dataclass(frozen=True)
class CaptureConfig:
    source: int | str = 0
    video_fps_override: float | None = None


@dataclass(frozen=True)
class AggregationConfig:
    driver_roi: tuple[float, float, float, float] = (0, 0, 1, 1)
    min_eye_detections: int = 1
    max_eye_detections: int = 2
    max_mouth_detections: int = 1


@dataclass(frozen=True)
class MetricsConfig:
    window_seconds: float = 60.0
    max_sample_gap_seconds: float = 0.5
    blink_min_seconds: float = 0.08
    blink_max_seconds: float = 0.8
    yawn_min_seconds: float = 1.5


@dataclass(frozen=True)
class FatigueConfig:
    closure_warning_seconds: float = 1.5
    closure_severe_seconds: float = 2.5
    perclos_warning: float = 0.25
    perclos_severe: float = 0.4
    min_valid_eye_seconds: float = 10.0
    min_eye_coverage: float = 0.6
    yawn_warning_count: int = 3
    recovery_seconds: float = 3.0


@dataclass(frozen=True)
class OutputConfig:
    directory: str = "runs"
    display: bool = True
    save_video: bool = False
    video_fps: float = 20.0
    beep: bool = False


@dataclass(frozen=True)
class AppConfig:
    model: ModelConfig
    capture: CaptureConfig
    aggregation: AggregationConfig
    metrics: MetricsConfig
    fatigue: FatigueConfig
    output: OutputConfig
    base_dir: Path

    def resolve(self, value: str) -> Path:
        path = Path(value).expanduser()
        return (path if path.is_absolute() else self.base_dir / path).resolve()


def _number(value, label, low=0, high=None, inclusive_low=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or (value < low if inclusive_low else value <= low)
            or (high is not None and value > high)):
        raise ValueError(f"Invalid {label}: {value!r}")


def _integer(value, label, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")


def validate_class_mapping(mapping):
    if not isinstance(mapping, dict) or set(mapping) != set(SEMANTICS):
        raise ValueError(f"model.classes must have exactly these semantic keys: {SEMANTICS}")
    values = list(mapping.values())
    if any(not isinstance(v, str) or not v.strip() or v != v.strip() for v in values):
        raise ValueError("Class names must be nonempty strings without surrounding spaces")
    if len(set(values)) != 4:
        raise ValueError("The four configured class names must be unique")


def _section(raw, name, cls):
    data = raw.get(name, {})
    if not isinstance(data, dict):
        raise ValueError(f"{name} must be an object")
    unknown = set(data) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"Unknown {name} options: {sorted(unknown)}")
    return cls(**data)


def load_config(path: str | Path) -> AppConfig:
    path = Path(path).resolve()
    # utf-8-sig also accepts files saved by Windows editors with a BOM.
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    sections = {"model": ModelConfig, "capture": CaptureConfig,
                "aggregation": AggregationConfig, "metrics": MetricsConfig,
                "fatigue": FatigueConfig, "output": OutputConfig}
    if not isinstance(raw, dict) or set(raw) - set(sections):
        raise ValueError("Config must be an object containing only supported sections")
    cfg = AppConfig(**{k: _section(raw, k, v) for k, v in sections.items()}, base_dir=path.parent)
    m, c, a, t, f, o = cfg.model, cfg.capture, cfg.aggregation, cfg.metrics, cfg.fatigue, cfg.output
    validate_class_mapping(m.classes)
    for label, value in (("weights", m.weights), ("device", m.device), ("output.directory", o.directory)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{label} must be a nonempty string")
    for label, value in (("confidence", m.confidence), ("iou", m.iou),
                         ("perclos_warning", f.perclos_warning), ("perclos_severe", f.perclos_severe),
                         ("min_eye_coverage", f.min_eye_coverage)):
        _number(value, label, high=1)
    _integer(m.image_size, "image_size")
    if not (type(c.source) is int and c.source >= 0) and not (isinstance(c.source, str) and c.source.strip()):
        raise ValueError("capture.source must be a camera integer >= 0 or nonempty video path/URL")
    if c.video_fps_override is not None:
        _number(c.video_fps_override, "video_fps_override")
    roi = a.driver_roi
    if not isinstance(roi, (list, tuple)) or len(roi) != 4:
        raise ValueError("driver_roi must be [x1,y1,x2,y2] normalized to 0..1")
    for value in roi:
        _number(value, "driver_roi coordinate", high=1, inclusive_low=True)
    if roi[0] >= roi[2] or roi[1] >= roi[3]:
        raise ValueError("driver_roi must satisfy x1 < x2 and y1 < y2")
    for label in ("min_eye_detections", "max_eye_detections", "max_mouth_detections"):
        _integer(getattr(a, label), label)
    if a.min_eye_detections > a.max_eye_detections:
        raise ValueError("min_eye_detections cannot exceed max_eye_detections")
    for item in fields(t):
        _number(getattr(t, item.name), item.name)
    for label in ("closure_warning_seconds", "closure_severe_seconds", "min_valid_eye_seconds"):
        _number(getattr(f, label), label)
    _number(f.recovery_seconds, "recovery_seconds", inclusive_low=True)
    _integer(f.yawn_warning_count, "yawn_warning_count")
    if t.blink_min_seconds > t.blink_max_seconds:
        raise ValueError("blink_min_seconds cannot exceed blink_max_seconds")
    if f.closure_warning_seconds >= f.closure_severe_seconds or f.perclos_warning >= f.perclos_severe:
        raise ValueError("Warning thresholds must be lower than severe thresholds")
    if f.min_valid_eye_seconds > t.window_seconds:
        raise ValueError("min_valid_eye_seconds cannot exceed window_seconds")
    _number(o.video_fps, "output.video_fps")
    for label in ("display", "save_video", "beep"):
        if type(getattr(o, label)) is not bool:
            raise ValueError(f"output.{label} must be true or false")
    return cfg
