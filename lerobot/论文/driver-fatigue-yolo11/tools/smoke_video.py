"""Optional real OpenCV I/O smoke; synthetic boxes, NOT model accuracy evaluation.

Run from project root after installing requirements: python tools/smoke_video.py
"""
from dataclasses import replace
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fatigue.app import run
from fatigue.config import load_config
from fatigue.types import Detection


class SyntheticDetector:
    def __init__(self, names):
        self.names = dict(enumerate(names.values()))
        self.classes = names
        self.index = 0

    def infer(self, frame):
        t = self.index / 10
        self.index += 1
        if t >= 21:
            return []
        eye = "closed_eye" if 12 <= t < 12.2 or 13 <= t < 16 else "open_eye"
        mouth = "open_mouth" if 17 <= t < 19 else "closed_mouth"
        return [Detection(self.classes[eye], 0.99, (210, 100, 250, 125)),
                Detection(self.classes[mouth], 0.99, (270, 230, 340, 270))]


def main():
    import argparse
    import csv
    import cv2
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", help="Override the smoke session output directory")
    args = parser.parse_args()
    config = load_config(Path(__file__).resolve().parents[1] / "config.json")
    if args.output_dir:
        config = replace(config, output=replace(config.output, directory=str(Path(args.output_dir).resolve())))
    with tempfile.TemporaryDirectory(prefix="fatigue-smoke-") as tmp:
        path = Path(tmp) / "synthetic.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 360))
        if not writer.isOpened():
            raise RuntimeError("MJPG codec unavailable")
        try:
            for i in range(220):
                frame = np.full((360, 640, 3), 40, np.uint8)
                cv2.putText(frame, f"SYNTHETIC I/O TEST {i}", (160, 330),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
                writer.write(frame)
        finally:
            writer.release()
        config = replace(config, capture=replace(config.capture, source=str(path), video_fps_override=10),
                         output=replace(config.output, display=False, save_video=True, beep=False))
        directory = run(config, detector=SyntheticDetector(config.model.classes))

    with (directory / "metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 220, len(rows)
    assert {r["state"] for r in rows} == {"normal", "warning", "severe", "insufficient_data"}
    assert sum(r["blink_event"] == "True" for r in rows) == 1
    assert sum(r["yawn_event"] == "True" for r in rows) == 1
    output = cv2.VideoCapture(str(directory / "annotated.mp4"))
    count = 0
    try:
        while True:
            ok, frame = output.read()
            if not ok:
                break
            assert frame.shape[:2] == (360, 640)
            count += 1
    finally:
        output.release()
    assert count == 220, count
    print(f"PASS: 220 frames, 4 states, 1 blink, 1 yawn-like event; MP4 decoded. Output: {directory}")


if __name__ == "__main__":
    main()
