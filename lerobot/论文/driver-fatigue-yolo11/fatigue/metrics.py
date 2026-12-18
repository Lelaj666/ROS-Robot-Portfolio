"""Time-weighted sliding window metrics, independent of inference rate.

Known adjacent samples delimit intervals attributed to the previous sample.
An unknown endpoint or a large sample gap contributes no valid eye time.
"""
from collections import deque
import math
from .config import MetricsConfig
from .types import Metrics, Observation, PartState as S


class MetricsEngine:
    def __init__(self, config: MetricsConfig):
        self.config = config
        self.intervals = deque()  # (start, end, previous eye state)
        self.blinks = deque()
        self.yawns = deque()
        self.first_time = None
        self.last_time = None
        self.last_eye = S.UNKNOWN
        self.last_mouth = S.UNKNOWN
        self.eye_start = None
        self.mouth_start = None
        self.blink_armed = False
        self.yawn_armed = True  # Initial sustained open mouth can count once.

    def update(self, timestamp: float, observation: Observation) -> Metrics:
        if not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError("Timestamp must be finite and nonnegative")
        if self.last_time is not None and timestamp <= self.last_time:
            raise ValueError("Timestamps must strictly increase; create a new engine after a seek/restart")
        eye, mouth = observation.eye, observation.mouth
        if self.first_time is None:
            self.first_time = timestamp
        dt = 0 if self.last_time is None else timestamp - self.last_time
        gap = dt > self.config.max_sample_gap_seconds
        if gap:
            self.eye_start = self.mouth_start = None
            self.blink_armed = False
        elif dt > 0 and self.last_eye != S.UNKNOWN and eye != S.UNKNOWN:
            self.intervals.append((self.last_time, timestamp, self.last_eye))

        blink_event = yawn_event = False
        if eye == S.CLOSED:
            if self.eye_start is None:
                self.eye_start = timestamp
                self.blink_armed = not gap and self.last_eye == S.OPEN
        elif eye == S.OPEN:
            if self.eye_start is not None and self.blink_armed:
                duration = timestamp - self.eye_start
                if self.config.blink_min_seconds - 1e-9 <= duration <= self.config.blink_max_seconds + 1e-9:
                    self.blinks.append(timestamp)
                    blink_event = True
            self.eye_start = None
            self.blink_armed = False
        else:
            self.eye_start = None
            self.blink_armed = False

        if mouth == S.OPEN:
            if self.mouth_start is None:
                self.mouth_start = timestamp
            if self.yawn_armed and timestamp - self.mouth_start >= self.config.yawn_min_seconds:
                self.yawns.append(timestamp)
                yawn_event = True
                self.yawn_armed = False
        else:
            self.mouth_start = None
            # Unknown/gaps cannot rearm an already counted open-mouth episode.
            if mouth == S.CLOSED:
                self.yawn_armed = True

        cutoff = timestamp - self.config.window_seconds
        while self.intervals and self.intervals[0][1] <= cutoff:
            self.intervals.popleft()
        valid = closed = 0.0
        for start, end, state in self.intervals:
            overlap = max(0.0, end - max(start, cutoff))
            valid += overlap
            if state == S.CLOSED:
                closed += overlap
        for events in (self.blinks, self.yawns):
            while events and events[0] <= cutoff:
                events.popleft()
        elapsed = min(self.config.window_seconds, timestamp - self.first_time)
        result = Metrics(
            timestamp, eye, mouth,
            timestamp - self.eye_start if self.eye_start is not None else 0.0,
            timestamp - self.mouth_start if self.mouth_start is not None else 0.0,
            closed / valid if valid > 0 else None,
            valid, min(1.0, valid / elapsed) if elapsed > 0 else 0.0, elapsed,
            len(self.blinks), len(self.yawns), blink_event, yawn_event, gap)
        self.last_time, self.last_eye, self.last_mouth = timestamp, eye, mouth
        return result
