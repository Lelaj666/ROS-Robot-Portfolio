#!/usr/bin/env python3
"""Read a video, run YOLO per frame, analyze fatigue, and save Chinese results.

File input is implemented and verified before camera/Qt integration. Source
timestamps drive fatigue calculations; wall-clock timers only measure speed.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime, timezone
import csv
import importlib.metadata
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Callable
import uuid

import cv2
import numpy as np
import yaml

from fatigue_analyzer import (FatigueAnalyzer, Observation, UNKNOWN, observation_from_record,
                              validate_config as validate_fatigue_config)
from predict_media import (Detector, H264Writer, VIDEO_EXTENSIONS, project_path, sha256,
                           validate_config as validate_detection_config, validate_video, write_json)
from visualization import (DETECTION_FOOTER_HEIGHT, FATIGUE_PANEL_HEIGHT, font_info,
                           render_detections, render_fatigue_panel)

HERE = Path(__file__).resolve().parent


class SourceClock:
    """Keep ordered trace time while making invalid PTS unusable as observations."""

    def __init__(self, fps):
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("输入视频缺少有效帧率，无法可靠计算持续时间")
        self.fps = fps
        self.previous = None

    def resolve(self, index, pts_ms):
        stamp = pts_ms / 1000
        reliable = math.isfinite(stamp) and stamp >= 0 and (self.previous is None or stamp > self.previous)
        basis = "source_pts"
        if not reliable:
            stamp = max(index / self.fps, self.previous + 1 / self.fps if self.previous is not None else 0)
            basis = "frame_index_fallback_observation_unknown"
        self.previous = stamp
        return stamp, basis, reliable


@dataclass
class FramePacket:
    """Same-frame evidence and BGR visualization for future UI workers."""

    image: np.ndarray
    detection: dict
    analysis: dict


class VideoProcessor:
    def __init__(self, config_path=HERE / "configs/video_processor.yaml", device=None,
                 detector_factory=Detector):
        self.config_path = Path(config_path).resolve()
        self.config = yaml.safe_load(self.config_path.read_text())
        self.detection_path = project_path(self.config["detection_config"])
        self.fatigue_path = project_path(self.config["fatigue_config"])
        self.detection_config = yaml.safe_load(self.detection_path.read_text())
        self.fatigue_config = yaml.safe_load(self.fatigue_path.read_text())
        if device:
            self.detection_config["inference"]["device"] = device
        validate_detection_config(self.detection_config)
        validate_fatigue_config(self.fatigue_config)
        if not self.detection_config.get("face_guidance", {}).get("enabled"):
            raise ValueError("疲劳分析需要启用驾驶员人脸定位和眼口空间过滤")
        for key in ("opencv_threads", "fps_window_frames", "progress_every_frames"):
            value = self.config["runtime"][key]
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"runtime.{key} 必须为正整数")
        self.detector_factory = detector_factory

    def process(self, source, *, max_frames=0, show=False,
                on_frame: Callable[[FramePacket], None] | None = None,
                stop_event: threading.Event | None = None):
        source = Path(source).expanduser().resolve()
        if not source.is_file() or source.suffix.lower() not in VIDEO_EXTENSIONS:
            raise ValueError(f"请输入存在的本地视频文件：{source}")
        if not isinstance(max_frames, int) or isinstance(max_frames, bool) or max_frames < 0:
            raise ValueError("max_frames 必须为非负整数，0 表示完整视频")
        if show and os.name != "nt" and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            raise ValueError("当前环境没有图形显示服务；请去掉 --show，生成视频后打开查看")
        cv2.setNumThreads(self.config["runtime"]["opencv_threads"])
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
        output = project_path(self.config["output_root"]) / f"{source.stem}_{run_id}"
        output.mkdir(parents=True, exist_ok=False)
        code_dir = output / "source_code"
        code_dir.mkdir()
        snapshots = {}
        for name in ("video_processor.py", "predict_media.py", "face_guidance.py", "fatigue_analyzer.py", "visualization.py"):
            destination = code_dir / name
            destination.write_bytes((HERE / name).read_bytes())
            snapshots[name] = {"path": str(destination), "sha256": sha256(destination)}
        (output / "config.yaml").write_text(yaml.safe_dump(self.config, sort_keys=False, allow_unicode=True))
        (output / "inference.yaml").write_text(yaml.safe_dump(self.detection_config, sort_keys=False, allow_unicode=True))
        (output / "fatigue.yaml").write_text(yaml.safe_dump(self.fatigue_config, sort_keys=False, allow_unicode=True))
        model = project_path(self.detection_config["weights"])
        face_model = project_path(self.detection_config["face_guidance"]["model"])
        model_before, face_before = sha256(model), sha256(face_model)
        manifest = {"schema_version": 2, "pipeline": "video_processor", "status": "running", "run_id": run_id,
                    "started_at_utc": datetime.now(timezone.utc).isoformat(),
                    "source": str(source), "source_sha256": sha256(source),
                    "weights": str(model), "weights_sha256_before": model_before,
                    "face_model": {"path": str(face_model), "sha256_before": face_before},
                    "effective_config": self.detection_config, "fatigue_config": self.fatigue_config,
                    "processor_config": self.config, "code_snapshots": snapshots,
                    "display_font": font_info(), "model_inference_rerun": True,
                    "max_frames": max_frames, "show_requested": show,
                    "scope": "per-frame video inference and rule-based fatigue analysis; no training",
                    "versions": {name: importlib.metadata.version(name) for name in
                                 ("ultralytics", "torch", "opencv-python", "pillow", "imageio-ffmpeg")}}
        write_json(output / "manifest.json", manifest)
        cap = writer = None
        window_created = False
        window_name = "Fatigue video (Q / Esc to stop)"
        total_started = time.perf_counter()
        try:
            cap = cv2.VideoCapture(str(source))
            if not cap.isOpened():
                raise ValueError("OpenCV 无法打开输入视频")
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            clock = SourceClock(fps)
            declared_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            read_started = time.perf_counter()
            ok, frame = cap.read()
            first_decode_ms = (time.perf_counter() - read_started) * 1000
            if not ok:
                raise ValueError("视频没有可解码的画面")
            height, width = frame.shape[:2]
            detector = self.detector_factory(self.detection_config)
            analyzer = FatigueAnalyzer(self.fatigue_config)
            manifest.update(device=detector.device, classes=detector.names,
                            input_video={"width": width, "height": height, "fps": fps, "declared_frames": declared_frames},
                            coordinate_format="xyxy pixels in original decoded frame",
                            video_timing="analysis uses source PTS; invalid PTS forces all observations UNKNOWN; output uses constant source FPS",
                            audio="output has no audio; source is unchanged",
                            setup_seconds=time.perf_counter() - total_started)
            write_json(output / "manifest.json", manifest)
            writer = H264Writer(output / "fatigue_video.mp4", width,
                                height + DETECTION_FOOTER_HEIGHT + FATIGUE_PANEL_HEIGHT, fps,
                                self.detection_config["video"])
            if show:
                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                window_created = True
            count = 0
            detected = eye_frames = mouth_frames = model_calls = invalid_time_frames = 0
            detection_ms = model_ms = 0.0
            classes = Counter()
            face_frames = 0
            rejections = Counter()
            rolling = deque(maxlen=self.config["runtime"]["fps_window_frames"])
            maximum_ready_perclos = None
            stop_reason = "end_of_file"
            decode_ms = first_decode_ms
            processing_started = time.perf_counter()
            fields = ["frame_index", "timestamp_s", "image_left_eye", "image_right_eye", "eyes", "mouth",
                      "continuous_closed_s", "mouth_open_s", "perclos_proxy", "perclos_ready", "eye_valid_fraction",
                      "fatigue_state", "alarm_active", "yawn_count", "yawn_in_progress", "predict_wall_ms",
                      "decode_ms", "analysis_ms", "render_ms", "encode_ms", "frame_processing_ms"]
            with (output / "detections.jsonl").open("w", buffering=1) as trace, \
                    (output / "analysis.jsonl").open("w", buffering=1) as analysis, \
                    (output / "events.jsonl").open("w", buffering=1) as events, \
                    (output / "metrics.csv").open("w", newline="", buffering=1) as metrics:
                table = csv.DictWriter(metrics, fieldnames=fields)
                table.writeheader()
                while True:
                    if stop_event is not None and stop_event.is_set():
                        stop_reason = "stop_requested"
                        break
                    step_started = time.perf_counter()
                    if frame.shape[:2] != (height, width):
                        raise ValueError("输入视频在处理中改变画面尺寸")
                    stamp, basis, timing_reliable = clock.resolve(count, float(cap.get(cv2.CAP_PROP_POS_MSEC)))
                    result, boxes, predict_ms = detector.predict(frame)
                    evidence = detector.last_evidence
                    record = {"schema_version": 2, "run_id": run_id, "frame_index": count,
                              "source_timestamp_s": stamp, "timestamp_basis": basis, "timing_reliable": timing_reliable,
                              "width": width, "height": height, "detections": boxes,
                              "detection_status": "DETECTED" if boxes else "UNKNOWN",
                              "predict_wall_ms": predict_ms,
                              "backend_speed_ms": {key: float(value) for key, value in result.speed.items()},
                              "face_guidance": evidence,
                              "recent_processing_fps": len(rolling) * 1000 / sum(rolling) if rolling else None}
                    phase = time.perf_counter()
                    if timing_reliable:
                        observation = observation_from_record(record, self.fatigue_config["observation"]["minimum_confidence"])
                    else:
                        observation = Observation(stamp, count, UNKNOWN, UNKNOWN, UNKNOWN, run_id)
                        invalid_time_frames += 1
                    status = analyzer.update(observation)
                    status["analysis_run_id"] = run_id
                    analysis_ms = (time.perf_counter() - phase) * 1000
                    phase = time.perf_counter()
                    image = render_fatigue_panel(render_detections(frame, record), status)
                    render_ms = (time.perf_counter() - phase) * 1000
                    phase = time.perf_counter()
                    writer.write(image)
                    encode_ms = (time.perf_counter() - phase) * 1000
                    if count in self.config["runtime"]["save_preview_frames"]:
                        encoded, buffer = cv2.imencode(".jpg", image)
                        if not encoded or not (output / f"frame_{count:06d}.jpg").write_bytes(buffer.tobytes()):
                            raise RuntimeError("无法保存结果预览图片")
                    shown_stop = False
                    if show:
                        cv2.imshow(window_name, image)
                        key = cv2.waitKey(1) & 0xFF
                        shown_stop = key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1
                    if on_frame is not None:
                        on_frame(FramePacket(image=image, detection=record, analysis=status))
                    step_ms = (time.perf_counter() - step_started) * 1000 + decode_ms
                    record["processing"] = {"decode_ms": decode_ms, "analysis_ms": analysis_ms,
                                            "render_ms": render_ms, "encode_ms": encode_ms,
                                            "frame_processing_ms": step_ms}
                    trace.write(json.dumps(record, allow_nan=False) + "\n")
                    analysis.write(json.dumps(status, allow_nan=False) + "\n")
                    for event in status["events"]:
                        events.write(json.dumps({**event, "analysis_run_id": run_id}, allow_nan=False) + "\n")
                    row = {key: status[key] for key in fields if key in status and key != "perclos_proxy"}
                    row.update(perclos_proxy=status["perclos_proxy"]["value"], perclos_ready=status["perclos_proxy"]["ready"],
                               eye_valid_fraction=status["perclos_proxy"]["valid_fraction"], predict_wall_ms=predict_ms,
                               **record["processing"])
                    table.writerow(row)
                    rolling.append((time.perf_counter() - step_started) * 1000 + decode_ms)
                    count += 1
                    detection_ms += predict_ms
                    model_ms += float(result.speed.get("inference", 0))
                    model_calls += not evidence["model_inference_skipped"]
                    detected += bool(boxes)
                    eye_frames += any(box["slot"] != "mouth" for box in boxes)
                    mouth_frames += any(box["slot"] == "mouth" for box in boxes)
                    face_frames += evidence["status"] == "FOUND"
                    classes.update(box["class_name"] for box in boxes)
                    rejections.update(item["reason"] for item in evidence["candidate_decisions"] if item["decision"] == "rejected")
                    p = status["perclos_proxy"]
                    if p["ready"]:
                        maximum_ready_perclos = max(maximum_ready_perclos or 0, p["value"])
                    if count % self.config["runtime"]["progress_every_frames"] == 0:
                        elapsed = time.perf_counter() - processing_started
                        print(f"已处理 {count}/{declared_frames or '未知'} 帧｜处理 {count / elapsed:.1f} 帧/秒｜打哈欠 {status['yawn_count']} 次", flush=True)
                    if shown_stop or (stop_event is not None and stop_event.is_set()):
                        stop_reason = "stop_requested"
                        break
                    if max_frames and count >= max_frames:
                        stop_reason = "frame_limit"
                        break
                    read_started = time.perf_counter()
                    ok, frame = cap.read()
                    decode_ms = (time.perf_counter() - read_started) * 1000
                    if not ok:
                        break
                for event in analyzer.finish():
                    events.write(json.dumps({**event, "analysis_run_id": run_id}, allow_nan=False) + "\n")
            if not count:
                raise ValueError("处理在第一帧之前停止，没有可用的结果视频")
            if stop_reason == "end_of_file" and declared_frames > 0 and count != declared_frames:
                raise ValueError(f"视频提前结束：应有 {declared_frames} 帧，实际解码 {count} 帧")
            closing_writer, writer = writer, None
            closing_writer.close()
            processing_s = time.perf_counter() - processing_started
            summary = {**analyzer.summary(), "frames_processed": count,
                       "frames_with_detections": detected, "frames_with_eye_boxes": eye_frames,
                       "frames_with_mouth_boxes": mouth_frames, "unknown_frames": count - detected,
                       "boxes_per_class": dict(classes), "model_inference_frames": model_calls,
                       "invalid_timestamp_frames": invalid_time_frames, "predict_fps": count * 1000 / detection_ms,
                       "model_forward_fps": model_calls * 1000 / model_ms if model_ms else None,
                       "processing_fps": count / processing_s, "processing_seconds": processing_s,
                       "setup_seconds": manifest["setup_seconds"], "stop_reason": stop_reason,
                       "partial_clip": stop_reason != "end_of_file" and (declared_frames <= 0 or count < declared_frames),
                       "maximum_ready_perclos_proxy": maximum_ready_perclos,
                       "artifact": str(output / "fatigue_video.mp4"),
                       "artifact_sha256": sha256(output / "fatigue_video.mp4"),
                       "model_inference_rerun": True, "face_guidance": {
                           "frames_with_driver_face": face_frames, "face_unknown_frames": count - face_frames,
                           "rejected_candidates_by_reason": dict(rejections)},
                       "fps_definition": "predict_fps includes face localization, YOLO and candidate filtering with first-call setup; processing_fps includes decoding, analysis, Chinese drawing, trace/CSV, callbacks/preview and encoder finalization, excluding model setup and post-run verification"}
            summary["output_verification"] = validate_video(output / "fatigue_video.mp4", count, fps)
            if sha256(source) != manifest["source_sha256"]:
                raise RuntimeError("源视频在处理期间发生变化")
            write_json(output / "summary.json", summary)
            manifest.update(status="stopped" if summary["partial_clip"] else "completed", summary=summary)
        except BaseException as exc:
            manifest.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                            error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            try:
                if cap is not None:
                    cap.release()
                if window_created:
                    cv2.destroyWindow(window_name)
                if writer is not None:
                    writer.close()
            finally:
                after, face_after = sha256(model), sha256(face_model)
                manifest.update(weights_sha256_after=after, weights_unchanged=after == model_before,
                                finished_at_utc=datetime.now(timezone.utc).isoformat())
                manifest["face_model"].update(sha256_after=face_after, unchanged=face_after == face_before)
                if after != model_before or face_after != face_before:
                    manifest.update(status="failed", error="处理期间模型哈希发生变化")
                write_json(output / "manifest.json", manifest)
            if after != model_before or face_after != face_before:
                raise RuntimeError("处理期间模型文件发生变化")
        write_json(HERE / "video_processor_latest.json", {"run_dir": str(output), "video": summary["artifact"],
                   "summary": str(output / "summary.json"), "status": manifest["status"]})
        print(json.dumps({"run_dir": str(output), **summary}, ensure_ascii=False, indent=2), flush=True)
        return output


def main():
    parser = argparse.ArgumentParser(description="逐帧检测视频并显示中文疲劳状态、保存可追溯数据")
    parser.add_argument("--source", type=Path, required=True, help="本地视频文件完整路径")
    parser.add_argument("--config", type=Path, default=HERE / "configs/video_processor.yaml")
    parser.add_argument("--device", help="auto、cpu 或 GPU 编号")
    parser.add_argument("--max-frames", type=int, default=0, help="0 表示完整视频")
    parser.add_argument("--show", action="store_true", help="在有图形桌面的环境中同步预览，Q 或 Esc 停止")
    args = parser.parse_args()
    VideoProcessor(args.config, args.device).process(args.source, max_frames=args.max_frames, show=args.show)


if __name__ == "__main__":
    main()
