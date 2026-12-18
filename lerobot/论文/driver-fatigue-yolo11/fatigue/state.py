"""Immediate escalation and timed recovery, with explicit data quality gating."""
from .config import FatigueConfig
from .types import Decision, FatigueState as F, Metrics, PartState as S


class FatigueLogic:
    def __init__(self, config: FatigueConfig):
        self.config = config
        self.state = F.INSUFFICIENT
        self.recovery_start = None

    def update(self, m: Metrics) -> Decision:
        c = self.config
        quality = (m.eye != S.UNKNOWN and not m.sample_gap and m.perclos is not None
                   and m.valid_eye_seconds >= c.min_valid_eye_seconds
                   and m.eye_coverage >= c.min_eye_coverage)
        severe, warning = [], []
        # A long closure is usable immediately, even during PERCLOS warm-up.
        if m.eye == S.CLOSED:
            if m.continuous_eye_closed >= c.closure_severe_seconds:
                severe.append("continuous_eye_closure")
            elif m.continuous_eye_closed >= c.closure_warning_seconds:
                warning.append("continuous_eye_closure")
        if quality:
            if m.perclos >= c.perclos_severe:
                severe.append("high_perclos")
            elif m.perclos >= c.perclos_warning:
                warning.append("high_perclos")
            if m.yawn_count >= c.yawn_warning_count:
                warning.append("repeated_yawn_like_events")
        if severe:
            target, reasons = F.SEVERE, tuple(severe)
        elif warning:
            target, reasons = F.WARNING, tuple(warning)
        elif quality:
            target, reasons = F.NORMAL, ("within_configured_thresholds",)
        else:
            target, reasons = F.INSUFFICIENT, ("eye_unknown_or_insufficient_window_coverage",)

        # Unknown evidence interrupts recovery; it is never labelled NORMAL.
        if target == F.INSUFFICIENT:
            self.state = target
            self.recovery_start = None
        else:
            rank = {F.INSUFFICIENT: -1, F.NORMAL: 0, F.WARNING: 1, F.SEVERE: 2}
            if rank[target] < rank[self.state]:
                if self.recovery_start is None:
                    self.recovery_start = m.timestamp
                if m.timestamp - self.recovery_start >= c.recovery_seconds:
                    self.state = target
                    self.recovery_start = None
                else:
                    reasons = ("holding_previous_alert_during_recovery",)
            else:
                self.state = target
                self.recovery_start = None
        return Decision(self.state, reasons)
