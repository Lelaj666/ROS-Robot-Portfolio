#!/usr/bin/env python3
"""Validate the exported dataset, fine-tune YOLO11n, and evaluate best.pt."""
import argparse
import json
import math
import os
import shutil
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image

HERE = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(HERE / ".ultralytics"))
DEFAULT_DATA = HERE.parent / "Fatigue_VisibleLight.v3-aug.yolov11"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def prepare_data(root):
    source = yaml.safe_load((root / "data.yaml").read_text())
    names = source["names"]
    nc = len(names)
    if source.get("nc", nc) != nc:
        raise ValueError("data.yaml: nc does not match names")
    report = {"dataset": str(root), "names": names, "splits": {}}
    problems = []
    for split in ("train", "valid", "test"):
        images = sorted(p for p in (root / split / "images").glob("*")
                        if p.suffix.lower() in IMAGE_EXTENSIONS)
        counts = Counter()
        missing, empty, invalid, corrupt = [], [], [], []
        for image in images:
            try:
                with Image.open(image) as im:
                    im.verify()
            except Exception as exc:
                corrupt.append(f"{image.name}: {exc}")
            label = root / split / "labels" / (image.stem + ".txt")
            if not label.is_file():
                missing.append(image.name)
                continue
            lines = label.read_text().splitlines()
            if not any(line.strip() for line in lines):
                empty.append(image.name)
            for number, line in enumerate(lines, 1):
                if not line.strip():
                    continue
                try:
                    values = list(map(float, line.split()))
                    if len(values) != 5 or not all(math.isfinite(v) for v in values):
                        raise ValueError("expected class and four finite coordinates")
                    cls, x, y, w, h = values
                    if not (cls == int(cls) and 0 <= cls < nc
                            and all(0 <= v <= 1 for v in (x, y, w, h))
                            and w > 0 and h > 0):
                        raise ValueError("invalid class or normalized bounding box")
                    counts[int(cls)] += 1
                except ValueError as exc:
                    invalid.append(f"{label.name}:{number}: {exc}")
        report["splits"][split] = {
            "images": len(images), "objects_per_class": dict(sorted(counts.items())),
            "missing_labels": len(missing), "empty_labels": len(empty),
            "invalid_labels": len(invalid), "corrupt_images": len(corrupt),
            "missing_examples": missing[:10], "empty_examples": empty[:10],
            "invalid_examples": invalid[:10], "corrupt_examples": corrupt[:10],
        }
        if split in ("train", "valid") and (not images or not sum(counts.values())):
            problems.append(f"{split}: no images or no annotated objects")
        if missing or invalid or corrupt:
            problems.append(f"{split}: missing labels={len(missing)}, "
                            f"invalid labels={len(invalid)}, corrupt images={len(corrupt)}")
    report["problems"] = problems
    (HERE / "dataset_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    config = {"path": str(root), "train": "train/images", "val": "valid/images",
              "names": names, "nc": nc}
    if report["splits"]["test"]["images"]:
        config["test"] = "test/images"
    data = HERE / "data.local.yaml"
    data.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    for split, info in report["splits"].items():
        print(f"{split}: images={info['images']}, missing={info['missing_labels']}, "
              f"empty={info['empty_labels']}, invalid={info['invalid_labels']}, "
              f"corrupt={info['corrupt_images']}", flush=True)
    if any(s["empty_labels"] for s in report["splits"].values()):
        print("Note: empty label files are treated as background; confirm these are intentional.", flush=True)
    return data, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", default="2", help="GPU index, e.g. 2; or cpu")
    parser.add_argument("--workers", type=int, default=0,
                        help="Data loader processes; 0 avoids this container's shared-memory limit")
    parser.add_argument("--name", default="yolo11n_fatigue")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    data, report = prepare_data(args.data_root.resolve())
    if report["problems"]:
        raise SystemExit("Dataset check failed; training has not started:\n  "
                         + "\n  ".join(report["problems"]))
    if args.audit_only:
        return

    if args.workers > 0 and Path("/dev/shm").exists():
        available = shutil.disk_usage("/dev/shm").free
        if available < 256 * 1024**2:
            print(f"/dev/shm has only {available / 1024**2:.0f} MiB available; "
                  "using --workers 0 to avoid DataLoader bus errors.", flush=True)
            args.workers = 0

    from ultralytics import YOLO
    model = YOLO(str(HERE / "yolo11n.pt"))
    model.train(data=str(data), epochs=args.epochs, imgsz=args.imgsz,
                batch=args.batch, device=args.device, workers=args.workers,
                project=str(HERE / "runs"), name=args.name,
                patience=20, seed=42, deterministic=True, save=True,
                save_period=10, plots=True, amp=True, pretrained=True)
    run = Path(model.trainer.save_dir)
    best = run / "weights" / "best.pt"
    summary = {"best_weights": str(best), "run_dir": str(run)}
    if report["splits"]["test"]["images"]:
        metrics = YOLO(str(best)).val(
            data=str(data), split="test", imgsz=args.imgsz, batch=args.batch,
            device=args.device, workers=args.workers, project=str(run),
            name="test", plots=True)
        summary["test_metrics"] = {k: float(v) for k, v in metrics.results_dict.items()}
    (run / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
