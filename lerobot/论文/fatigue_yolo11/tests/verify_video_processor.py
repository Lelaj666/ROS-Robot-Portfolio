#!/usr/bin/env python3
"""Verify an actual integrated run against its trace, CSV, video and model hashes."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fatigue_analyzer import FatigueAnalyzer, Observation, UNKNOWN, observation_from_record
from predict_media import sha256 as file_sha256, validate_video, write_json


def sha256(path):
    return file_sha256(Path(path))


def verify(path):
    path = Path(path).resolve()
    manifest = json.loads((path / "manifest.json").read_text())
    summary = json.loads((path / "summary.json").read_text())
    checks = set()

    def check(condition, name):
        if not condition:
            raise AssertionError(name)
        checks.add(name)

    check(manifest["pipeline"] == "video_processor", "actual integrated video pipeline")
    check(manifest["status"] == "completed" or
          (manifest["status"] == "stopped" and summary["partial_clip"]), "run completed or explicitly stopped")
    check(manifest["model_inference_rerun"] is True, "fresh inference pipeline rather than detection replay")
    check(manifest["weights_unchanged"] and sha256(manifest["weights"]) == manifest["weights_sha256_before"]
          == manifest["weights_sha256_after"], "best.pt unchanged")
    face = manifest["face_model"]
    check(face["unchanged"] and sha256(face["path"]) == face["sha256_before"] == face["sha256_after"], "face model unchanged")
    check(sha256(manifest["source"]) == manifest["source_sha256"], "source video unchanged")
    for source in manifest["code_snapshots"].values():
        check(sha256(source["path"]) == source["sha256"], "code snapshots match")
    font = manifest["display_font"]
    check(sha256(font["path"]) == font["sha256"], "Chinese font unchanged")
    check(sha256(summary["artifact"]) == summary["artifact_sha256"], "output video hash matches")
    trace = [json.loads(line) for line in (path / "detections.jsonl").open()]
    analyses = [json.loads(line) for line in (path / "analysis.jsonl").open()]
    events = [json.loads(line) for line in (path / "events.jsonl").open()]
    with (path / "metrics.csv").open() as f:
        table = list(csv.DictReader(f))
    check(len(trace) == len(analyses) == len(table) == summary["frames_processed"] > 0,
          "every frame has detection, analysis and CSV evidence")
    analyzer = FatigueAnalyzer(manifest["fatigue_config"])
    reproduced_events = []
    for index, (record, result, csv_row) in enumerate(zip(trace, analyses, table)):
        check(record["frame_index"] == result["frame_index"] == int(csv_row["frame_index"]) == index,
              "same frame indexes across all outputs")
        check(record["run_id"] == result["source_run_id"] == manifest["run_id"], "source session IDs consistent")
        if record["timing_reliable"]:
            observation = observation_from_record(record, manifest["fatigue_config"]["observation"]["minimum_confidence"])
        else:
            observation = Observation(record["source_timestamp_s"], index, UNKNOWN, UNKNOWN, UNKNOWN, manifest["run_id"])
        expected = analyzer.update(observation)
        expected["analysis_run_id"] = manifest["run_id"]
        check(expected == result, "analysis exactly reproduces from saved per-frame detections")
        reproduced_events.extend({**event, "analysis_run_id": manifest["run_id"]} for event in expected["events"])
        check(int(csv_row["yawn_count"]) == result["yawn_count"] and
              csv_row["fatigue_state"] == result["fatigue_state"], "CSV counts and state match")
        guidance = record["face_guidance"]
        accepted = {d["candidate_id"] for d in record["detections"]}
        check(accepted == {d["candidate_id"] for d in guidance["candidate_decisions"] if d["decision"] == "accepted"},
              "accepted eye/mouth candidates traceable")
        if guidance["status"] != "FOUND":
            check(not record["detections"] and result["eyes"] == result["mouth"] == UNKNOWN,
                  "lost face never creates closed-eye or yawn observations")
        if not record["timing_reliable"]:
            check(result["eyes"] == result["mouth"] == UNKNOWN, "invalid time samples remain UNKNOWN")
        if result["eyes"] == UNKNOWN:
            check(result["continuous_closed_s"] is None, "UNKNOWN does not accrue closed-eye time")
    reproduced_events.extend({**event, "analysis_run_id": manifest["run_id"]} for event in analyzer.finish())
    check(reproduced_events == events, "all alarm and yawn events reproduce with source frames")
    check(len({e["event_id"] for e in events}) == len(events), "event IDs unique")
    yawn_events = [e for e in events if e["type"] == "YAWN_DETECTED"]
    check(len(yawn_events) == summary["yawn_count"], "yawn total matches event count")
    check(all(e["observed_open_s"] > e["threshold_s"] + 1e-9 for e in yawn_events), "yawns strictly exceed configured duration")
    check(len({e["start_frame"] for e in yawn_events}) == len(yawn_events), "one yawn per continuous opening")
    check(summary["ground_truth_available"] is False and summary["false_alarm_count"] is None,
          "no unsupported accuracy or false-alarm claim")
    verified_video = validate_video(Path(summary["artifact"]), len(trace), manifest["input_video"]["fps"])
    check(verified_video == summary["output_verification"], "entire annotated video decodes")
    result = {"passed": True, "run_dir": str(path), "frames": len(trace), "checks": sorted(checks),
              "yawn_count": summary["yawn_count"], "alarm_count": summary["alarm_count"],
              "predict_fps": summary["predict_fps"], "processing_fps": summary["processing_fps"]}
    write_json(path / "verification.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    verify(parser.parse_args().run_dir)
