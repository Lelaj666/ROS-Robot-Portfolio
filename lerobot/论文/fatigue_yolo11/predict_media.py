#!/usr/bin/env python3
"""Stage 1: read-only YOLO inference with annotated media and per-frame evidence.

No eye aggregation, yawn classification, fatigue decisions, alarms or training.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import time
import uuid

HERE = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(HERE / ".ultralytics"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import cv2
import numpy as np
import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def project_path(value: str) -> Path:
    path = Path(value).expanduser()
    return (HERE / path).resolve() if not path.is_absolute() else path.resolve()


def validate_config(config: dict) -> None:
    options = config["inference"]
    for key in ("confidence", "nms_iou"):
        value = float(options[key])
        if not math.isfinite(value) or not 0 < value <= 1:
            raise ValueError(f"inference.{key} must be in (0, 1]")
    if int(options["image_size"]) < 32 or int(options["max_detections"]) < 1:
        raise ValueError("image_size and max_detections must be positive")
    if not 0 <= int(config["video"]["crf"]) <= 51:
        raise ValueError("video.crf must be between 0 and 51")
    if not 1 <= int(config["video"]["preview_frames"]) <= 30:
        raise ValueError("video.preview_frames must be between 1 and 30")
    face = config.get("face_guidance", {})
    if face.get("enabled"):
        for key in ("score_threshold", "nms_iou", "minimum_inside_fraction", "minimum_track_iou"):
            if not 0 < float(face[key]) <= 1:
                raise ValueError(f"face_guidance.{key} must be in (0, 1]")
        region = face["driver_search_region"]
        if len(region) != 4 or not (0 <= region[0] < region[2] <= 1 and 0 <= region[1] < region[3] <= 1):
            raise ValueError("driver_search_region must be normalized xyxy")
        if not 0 <= float(face["crop_padding"]) <= 0.5 or not 0 <= float(face["state_confidence_margin"]) <= 1:
            raise ValueError("Invalid face crop padding or state confidence margin")


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))
    temporary.replace(path)


def select_device(configured: str) -> str:
    if configured != "auto":
        return str(configured)
    import torch
    if not torch.cuda.is_available():
        return "cpu"
    # Use CUDA's actual device numbering, including CUDA_VISIBLE_DEVICES mappings.
    free = [(torch.cuda.mem_get_info(i)[0], i) for i in range(torch.cuda.device_count())]
    return str(max(free)[1])


class Detector:
    """Reusable frame detector; missing detections stay empty, without inferred states."""

    def __init__(self, config: dict, device: str | None = None):
        from ultralytics import YOLO
        self.weights = project_path(config["weights"])
        if not self.weights.is_file():
            raise FileNotFoundError(f"Weights not found: {self.weights}")
        self.model_hash = sha256(self.weights)
        expected = config.get("expected_weights_sha256")
        if expected and self.model_hash != expected:
            raise ValueError("best.pt SHA-256 differs from the configured trained model")
        self.options = config["inference"]
        self.config_recovery = config.get('eye_recovery', {})
        if self.config_recovery.get('enabled', False):
            if not config.get('face_guidance', {}).get('enabled'):
                raise ValueError('Eye recovery requires face guidance')
            if int(self.config_recovery.get('image_size', 320)) < 32:
                raise ValueError('Eye recovery image_size must be at least 32')
            if not 0.4 <= float(self.config_recovery.get('half_span', 0.9)) <= 1.5:
                raise ValueError('Eye recovery half_span must be in [0.4, 1.5]')
        self.device = select_device(device or str(self.options["device"]))
        self.model = YOLO(str(self.weights), task="detect")
        self.names = [self.model.names[i] for i in range(len(self.model.names))]
        if self.names != config["expected_classes"]:
            raise ValueError(f"Unexpected class order in model: {self.names}")
        self.guidance = None
        self.last_evidence = None
        if config.get("face_guidance", {}).get("enabled"):
            from face_guidance import DriverFaceGuidance
            self.guidance = DriverFaceGuidance(config["face_guidance"],
                                               project_path(config["face_guidance"]["model"]))

    def predict(self, frame: np.ndarray):
        start = time.perf_counter()
        self.last_evidence = None
        source = frame
        offset_x, offset_y = 0, 0
        if self.guidance:
            from ultralytics.engine.results import Results
            self.last_evidence = self.guidance.locate(frame)
            if self.last_evidence["status"] != "FOUND":
                self.last_evidence["model_inference_skipped"] = True
                empty = Results(frame, path="", names=self.model.names,
                                boxes=np.zeros((0, 6), dtype=np.float32),
                                speed={"preprocess": 0.0, "inference": 0.0, "postprocess": 0.0})
                return empty, [], (time.perf_counter() - start) * 1000
            offset_x, offset_y, x2, y2 = self.last_evidence["roi_xyxy"]
            source = frame[offset_y:y2, offset_x:x2]
            self.last_evidence["model_inference_skipped"] = False
        result = self.model.predict(
            source=source, imgsz=int(self.options["image_size"]),
            conf=float(self.options["confidence"]), iou=float(self.options["nms_iou"]),
            max_det=int(self.options["max_detections"]), device=self.device,
            save=False, verbose=False,
        )[0]
        boxes = result.boxes.data.cpu().numpy().copy()
        boxes[:, [0, 2]] += offset_x
        boxes[:, [1, 3]] += offset_y
        detections = [
            {"class_id": int(row[5]), "class_name": self.names[int(row[5])],
             "confidence": float(row[4]), "xyxy": [float(v) for v in row[:4]]}
            for row in boxes
        ]
        if self.guidance:
            from face_guidance import filter_candidates
            recovery = self.config_recovery
            speed = dict(result.speed)
            recovery_log = []
            if recovery.get('enabled', False):
                from face_guidance import eye_recovery_regions, translated_detections
                face = self.last_evidence['selected_face']
                _, _, initial_slots = filter_candidates(detections, face, self.guidance.options)
                regions = eye_recovery_regions(face, frame.shape[1], frame.shape[0],
                                               float(recovery.get('half_span', 0.9)))
                for slot, (x1, y1, x2, y2) in regions.items():
                    if initial_slots[slot] != 'UNKNOWN' or x2 <= x1 or y2 <= y1:
                        continue
                    patch = self.model.predict(
                        source=frame[y1:y2, x1:x2], imgsz=int(recovery.get('image_size', 320)),
                        conf=float(self.options['confidence']), iou=float(self.options['nms_iou']),
                        classes=[0, 2], max_det=int(self.options['max_detections']),
                        device=self.device, save=False, verbose=False)[0]
                    for key, value in patch.speed.items():
                        speed[key] = speed.get(key, 0.0) + value
                    candidates = translated_detections(patch.boxes.data.cpu().numpy(), self.names,
                                                       x1, y1, 'eye_patch_' + slot)
                    _, decisions, _ = filter_candidates(candidates, face, self.guidance.options)
                    # The patch can contain the neighbouring eye. Only use evidence
                    # assigned to the missing slot and retain competing classes.
                    detections.extend({k: v for k, v in item.items()
                                       if k not in ('candidate_id', 'decision', 'reason', 'slot')}
                                      for item in decisions if item['slot'] == slot)
                    recovery_log.append({'slot': slot, 'roi_xyxy': [x1, y1, x2, y2],
                                         'raw_detections': candidates, 'candidate_decisions': decisions})
            self.last_evidence['eye_recovery'] = recovery_log
            raw = [{**d, "candidate_id": i} for i, d in enumerate(detections)]
            filtered, decisions, slots = filter_candidates(
                raw, self.last_evidence["selected_face"], self.guidance.options)
            self.last_evidence.update(raw_detections=raw, candidate_decisions=decisions, slots=slots)
            detections = filtered
            selected_boxes = np.array([[*d["xyxy"], d["confidence"], d["class_id"]]
                                       for d in detections], dtype=np.float32).reshape(-1, 6)
            result = Results(frame, path="", names=self.model.names, boxes=selected_boxes, speed=speed)
        elapsed = (time.perf_counter() - start) * 1000
        return result, detections, elapsed


class H264Writer:
    """FFmpeg encoder fed BGR frames; no GUI or shared-memory worker processes."""

    def __init__(self, path: Path, width: int, height: int, fps: float, options: dict):
        import imageio_ffmpeg
        self.path = path
        self.shape = (height, width, 3)
        self.log = path.with_suffix(".ffmpeg.log").open("wb")
        self.process = subprocess.Popen(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error",
             "-n", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
             "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
             "-threads", "2", "-preset", options["preset"], "-crf", str(options["crf"]),
             "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.log,
        )

    def write(self, frame: np.ndarray) -> None:
        if frame.shape != self.shape:
            raise ValueError("Input video changed frame size during processing")
        self.process.stdin.write(frame.tobytes())

    def close(self) -> None:
        try:
            self.process.stdin.close()
        finally:
            try:
                code = self.process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
                raise RuntimeError("Video encoder did not finish")
            finally:
                self.log.close()
        if code:
            raise RuntimeError(f"Video encoding failed; see {self.path.with_suffix('.ffmpeg.log')}")


def render(result, record: dict) -> np.ndarray:
    from visualization import render_detections
    return render_detections(result.orig_img, record)


def validate_video(path: Path, expected_frames: int, expected_fps: float) -> dict:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise RuntimeError("Saved video could not be reopened")
        count = 0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            count += 1
        if count != expected_frames or not math.isclose(fps, expected_fps, rel_tol=0.001):
            raise RuntimeError(f"Output mismatch: decoded={count}/{expected_frames}, FPS={fps}/{expected_fps}")
        return {"decoded_frames": count, "fps": fps, "width": width, "height": height,
                "codec": "h264", "duration_s": count / fps}
    finally:
        cap.release()


def run(source: Path, config: dict, config_path: Path, device=None,
        max_frames=0, note="") -> Path:
    validate_config(config)
    source = source.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Source file not found: {source}")
    image_mode = source.suffix.lower() in IMAGE_EXTENSIONS
    if not image_mode and source.suffix.lower() not in VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported media extension: {source.suffix}")
    if max_frames < 0:
        raise ValueError("max-frames must be 0 (all frames) or a positive integer")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    output = project_path(config["output_root"]) / f"{source.stem}_{run_id}"
    output.mkdir(parents=True, exist_ok=False)
    snapshots = {}
    code_dir = output / "source_code"
    code_dir.mkdir()
    code_paths = [Path(__file__), HERE / "visualization.py"]
    if config.get("face_guidance", {}).get("enabled"):
        code_paths.append(HERE / "face_guidance.py")
    for code in code_paths:
        content = code.read_bytes()
        snapshot = code_dir / code.name
        snapshot.write_bytes(content)
        snapshots[code.name] = {"path": str(snapshot), "sha256": hashlib.sha256(content).hexdigest()}
    manifest = {
        "schema_version": 1, "run_id": run_id, "status": "running",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(source), "source_sha256": sha256(source),
        "config_path": str(config_path.resolve()), "effective_config": config,
        "script_sha256": snapshots[Path(__file__).name]["sha256"], "code_snapshots": snapshots, "note": note,
        "max_frames": max_frames, "frame_index_base": 0,
        "coordinate_format": "xyxy pixels in the original decoded frame (before footer/padding)",
        "scope": "four-class detection only; no fatigue or yawn decisions",
        "versions": {name: importlib.metadata.version(name) for name in
                     ("ultralytics", "torch", "opencv-python", "imageio-ffmpeg")},
    }
    write_json(output / "manifest.json", manifest)
    (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    detector = None
    cap = None
    writer = None
    try:
        detector = Detector(config, device)
        from visualization import font_info
        manifest["display_font"] = font_info()
        manifest.update(weights=str(detector.weights), weights_sha256_before=detector.model_hash,
                        classes=detector.names, device=detector.device)
        if detector.guidance:
            manifest["face_model"] = {"path": str(detector.guidance.model_path),
                                      "sha256_before": detector.guidance.model_hash,
                                      "purpose": "face localization only; original best.pt classifies eyes/mouth"}
            manifest["face_guidance_script_sha256"] = sha256(HERE / "face_guidance.py")
        write_json(output / "manifest.json", manifest)
        if image_mode:
            frame = cv2.imread(str(source))
            if frame is None:
                raise ValueError("Image could not be decoded")
            fps, declared_count = None, 1
        else:
            cap = cv2.VideoCapture(str(source))
            if not cap.isOpened():
                raise ValueError("Video could not be opened")
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError("Video has no valid FPS; supply a video with valid timing metadata")
            declared_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Video has no decodable first frame")
        height, width = frame.shape[:2]
        manifest["input_video"] = {"fps": fps, "declared_frames": declared_count,
                                   "width": width, "height": height} if cap else None
        manifest["video_timing"] = "source presentation timestamps in JSONL; output uses constant source FPS"
        manifest["audio"] = "visualization has no audio; original input is preserved"
        write_json(output / "manifest.json", manifest)
        if not image_mode:
            writer = H264Writer(output / "annotated.mp4", width, height + 64, fps, config["video"])
        count = 0
        found_frames = 0
        per_class = Counter()
        rejection_reasons = Counter()
        eye_frames = mouth_frames = face_frames = model_calls = 0
        elapsed_ms = 0.0
        backend_ms = 0.0
        previous_t = -1.0
        timer = time.perf_counter()
        preview_indices = set(np.linspace(0, max(0, (min(declared_count, max_frames) if max_frames else declared_count) - 1),
                                          int(config["video"]["preview_frames"]), dtype=int).tolist())
        preview_tiles = []
        with (output / "detections.jsonl").open("w", buffering=1) as trace:
            while True:
                result, boxes, wall_ms = detector.predict(frame)
                if image_mode:
                    timestamp, timing = None, "image"
                else:
                    timestamp = float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000
                    timing = "source_pts"
                    if not math.isfinite(timestamp) or timestamp < 0 or timestamp <= previous_t:
                        timestamp = max(count / fps, previous_t + 1 / fps)
                        timing = "frame_index_fallback"
                    previous_t = timestamp
                record = {"schema_version": 1, "run_id": run_id, "frame_index": count,
                          "source_timestamp_s": timestamp, "timestamp_basis": timing,
                          "width": width, "height": height, "detections": boxes,
                          "detection_status": "DETECTED" if boxes else "UNKNOWN",
                          "predict_wall_ms": wall_ms,
                          "backend_speed_ms": {k: float(v) for k, v in result.speed.items()}}
                if detector.last_evidence is not None:
                    record["face_guidance"] = detector.last_evidence
                    face_frames += detector.last_evidence["status"] == "FOUND"
                    rejection_reasons.update(d["reason"] for d in detector.last_evidence["candidate_decisions"]
                                             if d["decision"] == "rejected")
                trace.write(json.dumps(record, allow_nan=False) + "\n")
                elapsed_ms += wall_ms
                backend_ms += float(result.speed.get("inference", 0))
                model_calls += detector.last_evidence is None or not detector.last_evidence["model_inference_skipped"]
                found_frames += bool(boxes)
                per_class.update(x["class_name"] for x in boxes)
                eye_frames += any(x["class_name"] in ("open_eye", "closed_eye") for x in boxes)
                mouth_frames += any(x["class_name"] in ("open_mouth", "closed_mouth") for x in boxes)
                annotated = render(result, record)
                if image_mode:
                    if not cv2.imwrite(str(output / "annotated.jpg"), annotated):
                        raise RuntimeError("Could not write annotated image")
                else:
                    writer.write(annotated)
                if count in preview_indices or image_mode:
                    path = output / f"frame_{count:06d}.jpg"
                    if not cv2.imwrite(str(path), annotated):
                        raise RuntimeError("Could not save preview frame")
                    tile = cv2.resize(annotated, (480, round(480 * annotated.shape[0] / annotated.shape[1])))
                    preview_tiles.append(tile)
                count += 1
                if count % 100 == 0:
                    print(f"Processed {count}/{declared_count or '?'} frames", flush=True)
                if image_mode or (max_frames and count >= max_frames):
                    break
                ok, frame = cap.read()
                if not ok:
                    break
            if writer:
                writer.close()
                writer = None
        processing_s = time.perf_counter() - timer
        if not image_mode and declared_count > 0 and count < (min(declared_count, max_frames) if max_frames else declared_count):
            raise RuntimeError(f"Video ended before expected: decoded {count} of {declared_count} frames")
        if preview_tiles:
            rows = []
            for i in range(0, len(preview_tiles), 2):
                a = preview_tiles[i]
                b = preview_tiles[i + 1] if i + 1 < len(preview_tiles) else np.zeros_like(a)
                rows.append(np.hstack([a, b]))
            cv2.imwrite(str(output / "preview.jpg"), np.vstack(rows))
        artifact = output / ("annotated.jpg" if image_mode else "annotated.mp4")
        verification = {"image_decoded": cv2.imread(str(artifact)) is not None} if image_mode else validate_video(artifact, count, fps)
        source_hash_after = sha256(source)
        if source_hash_after != manifest["source_sha256"]:
            raise RuntimeError("Source file changed during prediction")
        summary = {
            "frames_processed": count, "frames_with_detections": found_frames,
            "frames_with_eye_boxes": eye_frames, "frames_with_mouth_boxes": mouth_frames,
            "unknown_frames": count - found_frames, "boxes_per_class": dict(per_class),
            "predict_fps": count * 1000 / elapsed_ms,
            "model_inference_frames": model_calls,
            "model_forward_fps": model_calls * 1000 / backend_ms if backend_ms else None,
            "processing_fps": count / processing_s, "processing_seconds": processing_s,
            "fps_definition": "predict_fps includes YOLO pre/inference/post and CPU box export, including first-call setup; processing_fps also includes decode, render, trace and encoding",
            "artifact": str(artifact), "artifact_sha256": sha256(artifact),
            "output_verification": verification,
            "partial_clip": bool(not image_mode and max_frames and count < declared_count),
        }
        if detector.guidance:
            summary["face_guidance"] = {"frames_with_driver_face": face_frames,
                                         "face_unknown_frames": count - face_frames,
                                         "rejected_candidates_by_reason": dict(rejection_reasons)}
        write_json(output / "summary.json", summary)
        manifest.update(status="completed", summary=summary)
        print(json.dumps({"run_dir": str(output), **summary}, indent=2), flush=True)
    except BaseException as exc:
        manifest.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                        error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        try:
            if cap:
                cap.release()
            if writer:
                writer.close()
        finally:
            if detector:
                after = sha256(detector.weights)
                manifest["weights_sha256_after"] = after
                manifest["weights_unchanged"] = after == detector.model_hash
                if not manifest["weights_unchanged"]:
                    manifest.update(status="failed", error="Weights changed during prediction")
                if detector.guidance:
                    face_after = sha256(detector.guidance.model_path)
                    manifest["face_model"].update(sha256_after=face_after,
                                                  unchanged=face_after == detector.guidance.model_hash)
                    if face_after != detector.guidance.model_hash:
                        manifest.update(status="failed", error="Face localization model changed during prediction")
            manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
            write_json(output / "manifest.json", manifest)
        if detector and not manifest["weights_unchanged"]:
            raise RuntimeError("Model hash changed during prediction")
        if detector and detector.guidance and not manifest["face_model"]["unchanged"]:
            raise RuntimeError("Face localization model hash changed during prediction")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Local image or video file")
    parser.add_argument("--config", type=Path, default=HERE / "configs/inference.yaml")
    parser.add_argument("--device", help="auto, cpu, or CUDA index")
    parser.add_argument("--max-frames", type=int, default=0, help="0 processes the complete video")
    parser.add_argument("--note", default="", help="Source provenance or purpose, saved in the manifest")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if args.device:
        config["inference"]["device"] = args.device
    run(args.source, config, args.config, max_frames=args.max_frames, note=args.note)


if __name__ == "__main__":
    main()
