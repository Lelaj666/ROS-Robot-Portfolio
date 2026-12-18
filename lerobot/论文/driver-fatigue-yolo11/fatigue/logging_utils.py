"""One CSV row per frame; JSONL for events; snapshot of effective configuration."""
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
import uuid
from .types import FatigueState as F

LOG = logging.getLogger(__name__)


class SessionLogger:
    def __init__(self, config, metadata=None):
        name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
        self.directory = config.resolve(config.output.directory) / name
        self.directory.mkdir(parents=True, exist_ok=False)
        snapshot = asdict(config)
        snapshot["base_dir"] = str(config.base_dir)
        (self.directory / "config.snapshot.json").write_text(
            json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
        (self.directory / "metadata.json").write_text(
            json.dumps(metadata or {}, ensure_ascii=False, indent=2), encoding="utf-8")
        self.csv_file = (self.directory / "metrics.csv").open("w", newline="", encoding="utf-8-sig")
        try:
            self.events_file = (self.directory / "events.jsonl").open("w", encoding="utf-8")
        except Exception:
            self.csv_file.close()
            raise
        self.writer = None
        self.previous_state = None

    def record(self, index, result):
        row = {"frame_index": index, **asdict(result.metrics),
               "state": result.decision.state.value, "reasons": ";".join(result.decision.reasons),
               "eye_reason": result.observation.eye_reason,
               "mouth_reason": result.observation.mouth_reason}
        if self.writer is None:
            self.writer = csv.DictWriter(self.csv_file, fieldnames=list(row))
            self.writer.writeheader()
        self.writer.writerow(row)
        if (result.decision.state != self.previous_state or result.metrics.blink_event
                or result.metrics.yawn_event):
            event = {"frame_index": index, "timestamp": result.metrics.timestamp,
                     "state": result.decision.state.value,
                     "state_changed": result.decision.state != self.previous_state,
                     "reasons": result.decision.reasons,
                     "blink_event": result.metrics.blink_event, "yawn_event": result.metrics.yawn_event}
            self.events_file.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
            self.events_file.flush()
        if result.decision.state != self.previous_state:
            LOG.info("t=%.2fs state=%s reasons=%s", result.metrics.timestamp,
                     result.decision.state.value, ", ".join(result.decision.reasons))
        self.previous_state = result.decision.state
        if index % 30 == 0:
            self.csv_file.flush()

    def close(self):
        self.csv_file.close()
        self.events_file.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class AlertNotifier:
    """Optional Windows sound on transitions; rate limited by real wall time."""
    def __init__(self, enabled=False):
        self.enabled = enabled
        self.previous = None
        self.last_beep = float("-inf")

    def update(self, decision):
        now = time.monotonic()
        if (self.enabled and decision.state != self.previous
                and decision.state in (F.WARNING, F.SEVERE) and now - self.last_beep >= 5):
            try:
                import winsound
                winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
                self.last_beep = now
            except (ImportError, RuntimeError):
                LOG.warning("System sound unavailable; visual and CSV alerts remain active")
        self.previous = decision.state
