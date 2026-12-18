#!/usr/bin/env python3
"""Check actual prediction artifacts, frame evidence, timestamps and model integrity."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import cv2


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify(run_dir):
    root = Path(run_dir).resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    checks = []

    def check(condition, message):
        if not condition:
            raise AssertionError(message)
        checks.append(message)

    check(manifest["status"] == "completed", "run completed successfully")
    for snapshot in manifest.get("code_snapshots", {}).values():
        check(digest(snapshot["path"]) == snapshot["sha256"], "runtime code snapshot hash matches")
    check(manifest["weights_unchanged"] is True
          and digest(manifest["weights"]) == manifest["weights_sha256_before"]
          == manifest["weights_sha256_after"], "original best.pt unchanged")
    check(digest(manifest["source"]) == manifest["source_sha256"], "source hash matches")
    artifact = Path(summary["artifact"])
    check(digest(artifact) == summary["artifact_sha256"], "visualization hash matches")
    rows = [json.loads(line) for line in (root / "detections.jsonl").read_text().splitlines()]
    check(len(rows) == summary["frames_processed"] > 0, "one trace record per processed frame")
    check([row["frame_index"] for row in rows] == list(range(len(rows))), "frame indexes contiguous from zero")
    check(all(row["run_id"] == manifest["run_id"] for row in rows), "all records refer to the same run")
    check(all((row["detection_status"] == "UNKNOWN") == (not row["detections"]) for row in rows),
          "empty detections remain UNKNOWN")
    check(all("fatigue_level" not in row and "yawn" not in row for row in rows),
          "stage 1 makes no fatigue or yawn decisions")
    guided = [row for row in rows if "face_guidance" in row]
    if guided:
        face_model = manifest["face_model"]
        check(face_model["unchanged"] and digest(face_model["path"]) == face_model["sha256_before"]
              == face_model["sha256_after"], "face localization model unchanged")
        for row in guided:
            face = row["face_guidance"]
            raw = face["raw_detections"]
            decisions = face["candidate_decisions"]
            accepted_ids = {d["candidate_id"] for d in row["detections"]}
            check(len(decisions) == len(raw), "every raw candidate has a traceable decision")
            check({d["candidate_id"] for d in decisions} == set(range(len(raw))), "raw candidate IDs complete")
            check(accepted_ids == {d["candidate_id"] for d in decisions if d["decision"] == "accepted"},
                  "rendered detections agree with accepted candidate decisions")
            check(all(d["reason"] for d in decisions), "every candidate decision includes a reason")
            check(len({d["slot"] for d in row["detections"]}) == len(row["detections"]),
                  "at most one accepted box per eye or mouth slot")
            for slot, state in face["slots"].items():
                assigned = [d for d in row["detections"] if d["slot"] == slot]
                check((not assigned and state == "UNKNOWN") or
                      (len(assigned) == 1 and assigned[0]["class_name"] == state),
                      "missing or ambiguous eye/mouth slots remain UNKNOWN")
            if face["status"] != "FOUND":
                check(not row["detections"] and not raw and face["roi_xyxy"] is None
                      and face["model_inference_skipped"], "lost face never reuses stale ROI or infers closed eyes")
    boxes = Counter()
    for row in rows:
        for detection in row["detections"]:
            class_id = detection["class_id"]
            check(0 <= class_id < len(manifest["classes"]), "valid class ID")
            check(detection["class_name"] == manifest["classes"][class_id], "class mapping matches best.pt")
            x1, y1, x2, y2 = detection["xyxy"]
            check(all(math.isfinite(x) for x in (x1, y1, x2, y2))
                  and 0 <= x1 < x2 <= row["width"] + 0.01
                  and 0 <= y1 < y2 <= row["height"] + 0.01, "box coordinates valid in source frame")
            check(manifest["effective_config"]["inference"]["confidence"] <= detection["confidence"] <= 1,
                  "confidence respects configuration")
            boxes[detection["class_name"]] += 1
    check(dict(boxes) == summary["boxes_per_class"], "class totals agree with per-frame trace")
    if artifact.suffix == ".mp4":
        timestamps = [row["source_timestamp_s"] for row in rows]
        check(all(math.isfinite(t) and t >= 0 for t in timestamps)
              and all(b > a for a, b in zip(timestamps, timestamps[1:])), "video timestamps strictly increasing")
        cap = cv2.VideoCapture(str(artifact))
        count = 0
        try:
            while True:
                ok, _ = cap.read()
                if not ok:
                    break
                count += 1
        finally:
            cap.release()
        check(count == len(rows), "every annotated video frame decodes and matches trace count")
    else:
        check(cv2.imread(str(artifact)) is not None, "annotated image decodes")
    result = {"passed": True, "checks": sorted(set(checks)),
              "frames": len(rows), "boxes_per_class": dict(boxes)}
    (root / "verification.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({"run_dir": str(root), **result}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    verify(parser.parse_args().run_dir)
