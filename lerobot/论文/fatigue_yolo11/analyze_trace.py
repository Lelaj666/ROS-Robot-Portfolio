#!/usr/bin/env python3
"""Replay accepted video detections through the standalone fatigue analyzer.

Uses source video timestamps, not replay wall time. No YOLO inference or training
is run here; this validates the temporal module before live video integration.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import uuid

import cv2
import yaml

from fatigue_analyzer import FatigueAnalyzer, observation_from_record
from predict_media import H264Writer, sha256, validate_video, write_json
from visualization import (DETECTION_FOOTER_HEIGHT, FATIGUE_PANEL_HEIGHT,
                           render_detections, render_fatigue_panel, font_info)

HERE = Path(__file__).resolve().parent


def draw_status(frame, result):
    return render_fatigue_panel(frame, result)


def replay(detection_run, config_path, render_video=False):
    detection_run = detection_run.resolve()
    source_manifest = json.loads((detection_run / "manifest.json").read_text())
    source_summary = json.loads((detection_run / "summary.json").read_text())
    if source_manifest["status"] != "completed" or not source_manifest.get("face_model"):
        raise ValueError("A completed face-guided detection run is required")
    trace = detection_run / "detections.jsonl"
    config = yaml.safe_load(config_path.read_text())
    analyzer = FatigueAnalyzer(config)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    output = HERE / "runs/fatigue_analysis" / run_id
    output.mkdir(parents=True, exist_ok=False)
    code_dir = output / "source_code"
    code_dir.mkdir()
    code_hashes = {}
    for name in ("fatigue_analyzer.py", "analyze_trace.py", "predict_media.py", "visualization.py"):
        content = (HERE / name).read_bytes()
        (code_dir / name).write_bytes(content)
        code_hashes[name] = hashlib.sha256(content).hexdigest()
    weights = Path(source_manifest["weights"])
    weights_before = sha256(weights)
    if weights_before != source_manifest["weights_sha256_before"]:
        raise ValueError("Original model no longer matches the source detection run")
    manifest = {"schema_version": 1, "run_id": run_id, "status": "running",
                "started_at_utc": datetime.now(timezone.utc).isoformat(),
                "source_detection_run": str(detection_run), "source_run_id": source_manifest["run_id"],
                "input_trace": str(trace), "trace_sha256": sha256(trace),
                "source_manifest_sha256": sha256(detection_run / "manifest.json"),
                "config": config, "code_sha256": code_hashes,
                "display_font": font_info(),
                "best_pt": str(weights), "best_pt_sha256_before": weights_before,
                "timing_basis": "source video timestamps; adjacent matching observations only",
                "scope": "temporal analysis replay; rule-based yawn count from continuous opening; no new YOLO inference or ground-truth validation"}
    write_json(output / "manifest.json", manifest)
    (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    cap = writer = None
    count = 0
    maximum_ready_perclos = None
    try:
        if render_video:
            video = Path(source_manifest["source"])
            if sha256(video) != source_manifest["source_sha256"]:
                raise ValueError("Original source video hash does not match")
            cap = cv2.VideoCapture(str(video))
            if not cap.isOpened():
                raise ValueError("Cannot read source annotated video")
            fps = cap.get(cv2.CAP_PROP_FPS)
            width, height = [int(cap.get(prop)) for prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)]
            writer = H264Writer(output / "fatigue_overlay.mp4", width,
                                height + DETECTION_FOOTER_HEIGHT + FATIGUE_PANEL_HEIGHT, fps,
                                {"preset": "veryfast", "crf": 20})
        fields = ["frame_index", "timestamp_s", "image_left_eye", "image_right_eye", "eyes", "mouth",
                  "continuous_closed_s", "left_closed_s", "right_closed_s", "mouth_open_s",
                  "perclos_proxy", "perclos_ready", "eye_valid_fraction", "eye_valid_window_s",
                  "fatigue_state", "alarm_active", "yawn_count", "yawn_in_progress", "confirmed_yawn_count"]
        started = time.perf_counter()
        with trace.open() as source, (output / "analysis.jsonl").open("w") as analysis, \
                (output / "events.jsonl").open("w") as events, \
                (output / "metrics.csv").open("w", newline="") as csv_file:
            table = csv.DictWriter(csv_file, fieldnames=fields)
            table.writeheader()
            for line in source:
                record = json.loads(line)
                if record["frame_index"] != count or record["run_id"] != source_manifest["run_id"]:
                    raise ValueError("Detection trace frame indexes or session ID do not match video")
                obs = observation_from_record(record, config["observation"]["minimum_confidence"])
                result = analyzer.update(obs)
                result["analysis_run_id"] = run_id
                analysis.write(json.dumps(result, allow_nan=False) + "\n")
                for event in result["events"]:
                    event["analysis_run_id"] = run_id
                    events.write(json.dumps(event, allow_nan=False) + "\n")
                p = result["perclos_proxy"]
                row = {key: result[key] for key in fields if key in result and key != "perclos_proxy"}
                row.update(left_closed_s=result["per_eye_closed_s"]["image_left_eye"],
                           right_closed_s=result["per_eye_closed_s"]["image_right_eye"],
                           perclos_proxy=p["value"], perclos_ready=p["ready"],
                           eye_valid_fraction=p["valid_fraction"], eye_valid_window_s=p["valid_eye_s"])
                table.writerow(row)
                if p["ready"]:
                    maximum_ready_perclos = max(maximum_ready_perclos or 0, p["value"])
                if cap:
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError("Annotated video ended before detection trace")
                    overlay = draw_status(render_detections(frame, record), result)
                    writer.write(overlay)
                    if count in (0, 301, 882, 1170, 2192):
                        cv2.imwrite(str(output / f"frame_{count:06d}.jpg"), overlay)
                count += 1
            for event in analyzer.finish():
                event["analysis_run_id"] = run_id
                events.write(json.dumps(event, allow_nan=False) + "\n")
        if count != source_summary["frames_processed"]:
            raise ValueError("Trace count does not match source summary")
        if cap:
            extra, _ = cap.read()
            if extra:
                raise ValueError("Annotated video has frames missing from trace")
        if writer:
            writer.close()
            writer = None
        processing_s = time.perf_counter() - started
        summary = analyzer.summary()
        summary.update(maximum_ready_perclos_proxy=maximum_ready_perclos,
                       replay_processing_seconds=processing_s,
                       replay_processing_fps=count / processing_s,
                       model_inference_rerun=False,
                       note="Replay FPS is not YOLO inference FPS; no annotated fatigue ground truth")
        if render_video:
            summary["video"] = str(output / "fatigue_overlay.mp4")
            summary["video_verification"] = validate_video(Path(summary["video"]), count, fps)
        if sha256(trace) != manifest["trace_sha256"]:
            raise ValueError("Input trace changed during replay")
        write_json(output / "summary.json", summary)
        manifest.update(status="completed", summary=summary)
        print(json.dumps({"run_dir": str(output), **summary}, indent=2), flush=True)
    except BaseException as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        try:
            if cap:
                cap.release()
            if writer:
                writer.close()
        finally:
            after = sha256(weights)
            manifest.update(best_pt_sha256_after=after, best_pt_unchanged=after == weights_before,
                            finished_at_utc=datetime.now(timezone.utc).isoformat())
            if after != weights_before:
                manifest.update(status="failed", error="Original model changed")
            write_json(output / "manifest.json", manifest)
        if after != weights_before:
            raise RuntimeError("Original model changed during analysis")
    write_json(HERE / "fatigue_analysis_latest.json", {"run_dir": str(output),
               "summary": str(output / "summary.json"), "video": str(output / "fatigue_overlay.mp4") if render_video else None})
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detection-run", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=HERE / "configs/fatigue.yaml")
    parser.add_argument("--render-video", action="store_true")
    args = parser.parse_args()
    replay(args.detection_run, args.config, args.render_video)
