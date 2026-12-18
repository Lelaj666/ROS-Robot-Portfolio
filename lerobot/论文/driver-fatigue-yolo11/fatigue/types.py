"""Dependency-free values shared by inference, metrics and future GUI adapters."""
from dataclasses import dataclass
from enum import Enum


class PartState(str, Enum):
    OPEN = "open"
    CLOSED = "closed"
    UNKNOWN = "unknown"


class FatigueState(str, Enum):
    NORMAL = "normal"
    WARNING = "warning"
    SEVERE = "severe"
    INSUFFICIENT = "insufficient_data"


@dataclass(frozen=True)
class Detection:
    name: str
    confidence: float
    xyxy: tuple[float, float, float, float]


@dataclass(frozen=True)
class Observation:
    eye: PartState
    mouth: PartState
    eye_reason: str = ""
    mouth_reason: str = ""


@dataclass(frozen=True)
class Metrics:
    timestamp: float
    eye: PartState
    mouth: PartState
    continuous_eye_closed: float
    continuous_mouth_open: float
    perclos: float | None
    valid_eye_seconds: float
    eye_coverage: float
    window_elapsed_seconds: float
    blink_count: int
    yawn_count: int
    blink_event: bool
    yawn_event: bool
    sample_gap: bool = False


@dataclass(frozen=True)
class Decision:
    state: FatigueState
    reasons: tuple[str, ...]
