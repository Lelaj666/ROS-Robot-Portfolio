"""Timestamp-driven experimental fatigue analysis, independent of YOLO/OpenCV.

PERCLOS here is a binary-class proxy, not a measurement of 80% eyelid closure.
Unknown observations and sample gaps never accrue closed-eye exposure.
Only adjacent agreeing observations define an observed interval. Transitions
are conservatively unknown; no time is extrapolated beyond the final sample.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import math

OPEN, CLOSED, UNKNOWN = "OPEN", "CLOSED", "UNKNOWN"


@dataclass(frozen=True)
class Observation:
    timestamp_s: float
    frame_index: int
    image_left_eye: str = UNKNOWN
    image_right_eye: str = UNKNOWN
    mouth: str = UNKNOWN
    source_run_id: str = ""


def observation_from_record(record, minimum_confidence=0.5):
    """Consume accepted face-guided candidates; raw whole-frame boxes are unsafe."""
    guidance = record.get("face_guidance")
    if guidance is None:
        raise ValueError("Fatigue input requires face-guided, spatially filtered detections")
    values = {s: UNKNOWN for s in ("image_left_eye", "image_right_eye", "mouth")}
    if guidance.get("status") == "FOUND":
        for slot in values:
            boxes = [d for d in record["detections"] if d.get("slot") == slot
                     and d["confidence"] >= minimum_confidence]
            if len(boxes) != 1:
                continue
            box = boxes[0]
            expected = ("open_mouth", "closed_mouth") if slot == "mouth" else ("open_eye", "closed_eye")
            if box["class_name"] in expected and guidance["slots"].get(slot) == box["class_name"]:
                values[slot] = OPEN if box["class_name"].startswith("open_") else CLOSED
    timestamp = record.get("source_timestamp_s")
    if timestamp is None:
        raise ValueError("Video source timestamps are required")
    return Observation(float(timestamp), int(record["frame_index"]), source_run_id=record["run_id"], **values)


def validate_config(config):
    if config["observation"]["eye_aggregation"] != "both_eyes_agree":
        raise ValueError("Only conservative both_eyes_agree aggregation is implemented")
    if config["mouth"]["yawn_alone_triggers_fatigue"] is not False:
        raise ValueError("A yawn alone must not determine fatigue")
    for section in ("timing", "perclos", "eyes", "mouth", "alarm"):
        for name, value in config[section].items():
            if isinstance(value, bool):
                continue
            if not math.isfinite(float(value)) or value <= 0:
                raise ValueError(f"{section}.{name} must be finite and positive")
    p = config["perclos"]
    if not 0 < p["recovery_fraction"] < p["warning_fraction"] < p["fatigue_fraction"] <= 1:
        raise ValueError("PERCLOS recovery/warning/fatigue fractions must increase in (0,1]")
    if p["minimum_valid_s"] > p["window_s"] or p["minimum_valid_fraction"] > 1:
        raise ValueError("Invalid PERCLOS readiness settings")
    if config["eyes"]["warning_closed_s"] >= config["eyes"]["fatigue_closed_s"]:
        raise ValueError("Eye warning must precede fatigue")
    if not 0 < config["observation"]["minimum_confidence"] <= 1:
        raise ValueError("Invalid observation confidence")


class FatigueAnalyzer:
    def __init__(self, config):
        validate_config(config)
        self.config = config
        self.previous = None
        self.first_t = None
        self.intervals = deque()
        self.closures = {}
        self.closure_id = 0
        self.active_closure = None
        self.eye_starts = {"image_left_eye": None, "image_right_eye": None}
        self.mouth_start = None
        self.mouth_start_frame = None
        self.mouth_yawn_counted = False
        self.yawn_count = 0
        self.state = UNKNOWN
        self.alarm_active = False
        self.episode_alarm_emitted = False
        self.episode_suppression_logged = False
        self.last_alarm_t = None
        self.recovery_start = None
        self.max_closed_s = 0.0
        self.max_mouth_open_s = 0.0
        self.state_frames = Counter()
        self.events_count = Counter()
        self.alarm_times = []
        self.total_valid_eye_s = 0.0
        self.total_unknown_eye_s = 0.0
        self.frames = 0
        self.event_sequence = 0
        self.finished = False

    @staticmethod
    def aggregate(observation):
        a, b = observation.image_left_eye, observation.image_right_eye
        return a if a == b and a in (OPEN, CLOSED) else UNKNOWN

    def event(self, kind, observation, **details):
        self.event_sequence += 1
        self.events_count[kind] += 1
        item = {"event_id": f"{observation.source_run_id or 'session'}:{self.event_sequence:06d}",
                "type": kind, "timestamp_s": observation.timestamp_s,
                "frame_index": observation.frame_index, "source_run_id": observation.source_run_id, **details}
        self.current_events.append(item)

    def _eyes(self, obs, aggregate, continuous):
        prior = self.previous
        prior_eye = self.aggregate(prior) if prior else UNKNOWN
        if self.active_closure is not None and (aggregate != CLOSED or not continuous):
            run = self.closures[self.active_closure]
            self.event("EYE_CLOSURE_ENDED", obs, start_s=run["start"], end_s=run["last"],
                       start_frame=run["frame"], duration_s=run["last"] - run["start"],
                       interrupted=aggregate == UNKNOWN or not continuous)
            self.active_closure = None
        if aggregate == CLOSED:
            if self.active_closure is None:
                self.closure_id += 1
                self.active_closure = self.closure_id
                self.closures[self.closure_id] = {"start": obs.timestamp_s, "last": obs.timestamp_s,
                                                  "frame": obs.frame_index, "slow": False}
                self.event("EYE_CLOSURE_STARTED", obs)
            run = self.closures[self.active_closure]
            run["last"] = obs.timestamp_s
            duration = obs.timestamp_s - run["start"]
            run["slow"] = duration + 1e-9 >= self.config["perclos"]["minimum_slow_closure_s"]
            self.max_closed_s = max(self.max_closed_s, duration)
        else:
            duration = None if aggregate == UNKNOWN else 0.0
        per_eye = {}
        for slot in self.eye_starts:
            value = getattr(obs, slot)
            if value == CLOSED:
                if self.eye_starts[slot] is None or not continuous or getattr(prior, slot, UNKNOWN) != CLOSED:
                    self.eye_starts[slot] = obs.timestamp_s
                per_eye[slot] = obs.timestamp_s - self.eye_starts[slot]
            else:
                self.eye_starts[slot] = None
                per_eye[slot] = None if value == UNKNOWN else 0.0
        if prior:
            interval_state = aggregate if continuous and aggregate == prior_eye else UNKNOWN
            self.intervals.append((prior.timestamp_s, obs.timestamp_s, interval_state,
                                   self.active_closure if interval_state == CLOSED else None))
            dt = obs.timestamp_s - prior.timestamp_s
            if interval_state == UNKNOWN:
                self.total_unknown_eye_s += dt
            else:
                self.total_valid_eye_s += dt
        return duration, per_eye

    def _perclos(self, now):
        options = self.config["perclos"]
        cutoff = now - options["window_s"]
        while self.intervals and self.intervals[0][1] <= cutoff:
            self.intervals.popleft()
        ids = {i[3] for i in self.intervals if i[3] is not None}
        if self.active_closure is not None:
            ids.add(self.active_closure)
        self.closures = {key: value for key, value in self.closures.items() if key in ids}
        valid = closed = 0.0
        for start, end, state, closure_id in self.intervals:
            duration = end - max(start, cutoff)
            if state in (OPEN, CLOSED):
                valid += duration
            if state == CLOSED and self.closures[closure_id]["slow"]:
                closed += duration
        elapsed = min(options["window_s"], now - self.first_t)
        coverage = valid / elapsed if elapsed > 0 else 0.0
        ready = valid + 1e-9 >= options["minimum_valid_s"] and coverage + 1e-9 >= options["minimum_valid_fraction"]
        return {"value": closed / valid if valid > 0 else None, "ready": ready,
                "window_s": elapsed, "valid_eye_s": valid, "slow_closed_s": closed,
                "valid_fraction": min(1.0, coverage), "definition": "binary_class_slow_closure_proxy"}

    def _mouth(self, obs, continuous):
        prior = self.previous
        value = obs.mouth
        if self.mouth_start is not None and (value != OPEN or not continuous):
            duration = prior.timestamp_s - self.mouth_start
            opening = {"start_s": self.mouth_start, "end_s": prior.timestamp_s,
                       "start_frame": self.mouth_start_frame, "duration_s": duration}
            self.event("MOUTH_OPEN_ENDED", obs, **opening,
                       interrupted=value == UNKNOWN or not continuous,
                       yawn_counted=self.mouth_yawn_counted)
            if self.mouth_yawn_counted:
                self.event("YAWN_ENDED", obs, **opening,
                           end_reason="mouth_closed" if value == CLOSED and continuous else "observation_interrupted")
            self.mouth_start = None
            self.mouth_yawn_counted = False
        if value == OPEN:
            if self.mouth_start is None:
                self.mouth_start = obs.timestamp_s
                self.mouth_start_frame = obs.frame_index
                self.mouth_yawn_counted = False
                self.event("MOUTH_OPEN_STARTED", obs)
            duration = obs.timestamp_s - self.mouth_start
            self.max_mouth_open_s = max(self.max_mouth_open_s, duration)
            threshold = self.config["mouth"]["yawn_open_s"]
            # A tiny tolerance avoids counting floating-point representations of
            # exactly 2.0 seconds as strictly greater than the threshold.
            if not self.mouth_yawn_counted and duration > threshold + 1e-9:
                self.mouth_yawn_counted = True
                self.yawn_count += 1
                self.event("YAWN_DETECTED", obs, start_s=self.mouth_start,
                           start_frame=self.mouth_start_frame, observed_open_s=duration,
                           threshold_s=threshold, comparison=">", count=self.yawn_count,
                           classification_basis="continuous_mouth_open_duration",
                           verified_by_ground_truth=False)
        else:
            duration = None if value == UNKNOWN else 0.0
        return duration

    def _state(self, obs, eyes, closed_s, perclos, continuous):
        reasons = []
        if eyes == UNKNOWN:
            risk = UNKNOWN
            reasons.append("eyes_not_reliably_observed")
        else:
            critical_closed = closed_s is not None and closed_s + 1e-9 >= self.config["eyes"]["fatigue_closed_s"]
            warn_closed = closed_s is not None and closed_s + 1e-9 >= self.config["eyes"]["warning_closed_s"]
            critical_perclos = perclos["ready"] and perclos["value"] >= self.config["perclos"]["fatigue_fraction"]
            warn_perclos = perclos["ready"] and perclos["value"] >= self.config["perclos"]["warning_fraction"]
            risk = "FATIGUED" if critical_closed or critical_perclos else "WARNING" if warn_closed or warn_perclos else "NORMAL"
            if warn_closed:
                reasons.append("continuous_eye_closure")
            if warn_perclos:
                reasons.append("elevated_perclos_proxy")
        if risk == "FATIGUED":
            if not self.alarm_active:
                self.alarm_active = True
                self.episode_alarm_emitted = False
                self.episode_suppression_logged = False
                self.event("FATIGUE_EPISODE_STARTED", obs, reasons=reasons)
            self.recovery_start = None
            cooldown_ok = self.last_alarm_t is None or obs.timestamp_s - self.last_alarm_t >= self.config["alarm"]["cooldown_s"]
            if not self.episode_alarm_emitted and cooldown_ok:
                self.event("ALARM_TRIGGER", obs, reasons=reasons)
                self.last_alarm_t = obs.timestamp_s
                self.alarm_times.append(obs.timestamp_s)
                self.episode_alarm_emitted = True
            elif not self.episode_alarm_emitted and not self.episode_suppression_logged:
                self.event("ALARM_SUPPRESSED", obs, reason="cooldown", previous_alarm_s=self.last_alarm_t)
                self.episode_suppression_logged = True
            target = "FATIGUED"
        elif self.alarm_active:
            if risk == UNKNOWN:
                self.recovery_start = None
                target = UNKNOWN
            else:
                recovered_perclos = not perclos["ready"] or perclos["value"] < self.config["perclos"]["recovery_fraction"]
                if risk == "NORMAL" and eyes == OPEN and recovered_perclos:
                    if self.recovery_start is None or not continuous:
                        self.recovery_start = obs.timestamp_s
                    if obs.timestamp_s - self.recovery_start + 1e-9 >= self.config["alarm"]["recovery_confirm_s"]:
                        self.alarm_active = False
                        self.event("ALARM_CLEARED", obs, reason="observed_stable_recovery")
                        self.recovery_start = None
                        target = "NORMAL"
                    else:
                        target = "RECOVERING"
                else:
                    self.recovery_start = None
                    target = "FATIGUED"
        else:
            self.recovery_start = None
            target = risk
        if target != self.state:
            self.event("STATE_CHANGED", obs, previous=self.state, current=target, reasons=reasons,
                       alarm_active=self.alarm_active)
        self.state = target
        return risk, reasons

    def update(self, obs):
        if self.finished:
            raise ValueError("Analyzer has been finalized; create a new session")
        if not math.isfinite(obs.timestamp_s) or obs.timestamp_s < 0:
            raise ValueError("Observation timestamp must be finite and nonnegative")
        for state in (obs.image_left_eye, obs.image_right_eye, obs.mouth):
            if state not in (OPEN, CLOSED, UNKNOWN):
                raise ValueError(f"Invalid observed state: {state}")
        if self.previous and (obs.timestamp_s <= self.previous.timestamp_s or obs.frame_index <= self.previous.frame_index):
            raise ValueError("Timestamps and frame indexes must strictly increase")
        if self.previous and obs.source_run_id != self.previous.source_run_id:
            raise ValueError("A new source requires a new analyzer session")
        self.current_events = []
        if self.first_t is None:
            self.first_t = obs.timestamp_s
        dt = obs.timestamp_s - self.previous.timestamp_s if self.previous else 0.0
        continuous = bool(self.previous and obs.frame_index == self.previous.frame_index + 1
                          and dt <= self.config["timing"]["maximum_sample_gap_s"] + 1e-9)
        if self.previous and not continuous:
            self.event("SAMPLE_GAP", obs, previous_timestamp_s=self.previous.timestamp_s, gap_s=dt)
        eyes = self.aggregate(obs)
        closed_s, per_eye = self._eyes(obs, eyes, continuous)
        mouth_s = self._mouth(obs, continuous)
        perclos = self._perclos(obs.timestamp_s)
        risk, reasons = self._state(obs, eyes, closed_s, perclos, continuous)
        self.state_frames[self.state] += 1
        self.frames += 1
        result = {"schema_version": 2, "frame_index": obs.frame_index, "timestamp_s": obs.timestamp_s,
                  "source_run_id": obs.source_run_id, "image_left_eye": obs.image_left_eye,
                  "image_right_eye": obs.image_right_eye, "eyes": eyes, "mouth": obs.mouth,
                  "continuous_closed_s": closed_s, "per_eye_closed_s": per_eye,
                  "mouth_open_s": mouth_s, "perclos_proxy": perclos, "fatigue_state": self.state,
                  "instantaneous_risk": risk, "alarm_active": self.alarm_active,
                  "recovery_observed_s": obs.timestamp_s - self.recovery_start if self.recovery_start is not None else 0.0,
                  "yawn_count": self.yawn_count, "yawn_in_progress": self.mouth_yawn_counted,
                  "yawn_rule_threshold_s": self.config["mouth"]["yawn_open_s"],
                  "confirmed_yawn_count": None,
                  "reasons": reasons, "events": list(self.current_events)}
        self.previous = obs
        return result

    def finish(self):
        if self.finished:
            return []
        self.current_events = []
        if self.previous:
            if self.mouth_start is not None:
                opening = {"start_s": self.mouth_start, "end_s": self.previous.timestamp_s,
                           "start_frame": self.mouth_start_frame,
                           "duration_s": self.previous.timestamp_s - self.mouth_start}
                self.event("MOUTH_OPEN_ENDED", self.previous, **opening,
                           interrupted=True, yawn_counted=self.mouth_yawn_counted, end_reason="stream_end")
                if self.mouth_yawn_counted:
                    self.event("YAWN_ENDED", self.previous, **opening, end_reason="stream_end")
            self.event("SESSION_ENDED", self.previous, alarm_active=self.alarm_active,
                       note="No time extrapolated after the last observation; no automatic alarm recovery")
        self.finished = True
        return list(self.current_events)

    def summary(self):
        return {"frames": self.frames, "duration_s": self.previous.timestamp_s - self.first_t if self.previous else 0,
                "state_frames": dict(self.state_frames), "maximum_continuous_closed_s": self.max_closed_s,
                "maximum_mouth_open_s": self.max_mouth_open_s, "observed_valid_eye_s": self.total_valid_eye_s,
                "unknown_or_transition_eye_s": self.total_unknown_eye_s,
                "yawn_count": self.yawn_count, "yawn_rule_threshold_s": self.config["mouth"]["yawn_open_s"],
                "confirmed_yawn_count": None,
                "alarm_count": len(self.alarm_times), "alarm_times_s": self.alarm_times,
                "alarm_active_at_end": self.alarm_active, "event_counts": dict(self.events_count),
                "false_alarm_count": None, "ground_truth_available": False}
