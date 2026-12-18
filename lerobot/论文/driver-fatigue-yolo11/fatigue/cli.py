import argparse
from dataclasses import replace
import json
import logging
from pathlib import Path
import sys
from .config import load_config


def main(argv=None):
    parser = argparse.ArgumentParser(description="YOLO11 driver fatigue research prototype")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parent.parent / "config.json")
    parser.add_argument("--weights", help="Local .pt path, relative to the config directory")
    parser.add_argument("--source", help="Camera index, video path relative to config, or RTSP/HTTP stream URL")
    parser.add_argument("--no-display", action="store_true", help="Disable OpenCV windows")
    parser.add_argument("--max-frames", type=int, help="Stop after a positive number of frames")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-config", action="store_true", help="Validate settings only; no weights required")
    mode.add_argument("--check-model", action="store_true", help="Load checkpoint and validate the four names; no camera")
    mode.add_argument("--smoke", action="store_true", help="Run synthetic algorithm demo; no third-party dependencies")
    args = parser.parse_args(argv)
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames must be positive")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        config = load_config(args.config)
        if args.weights is not None:
            config = replace(config, model=replace(config.model, weights=args.weights))
        if args.source is not None:
            source = int(args.source) if args.source.isdecimal() else args.source
            config = replace(config, capture=replace(config.capture, source=source))
        if args.no_display:
            config = replace(config, output=replace(config.output, display=False))
        if args.check_config:
            print("Configuration OK (weights, model names and capture source have not been opened).")
        elif args.smoke:
            from .smoke import run_smoke
            print(json.dumps(run_smoke(config), indent=2))
        elif args.check_model:
            from .detector import YOLODetector
            detector = YOLODetector(config.model, config.resolve(config.model.weights))
            print("Model classes OK:", detector.names)
        else:
            from .app import run
            print("Saved session:", run(config, args.max_frames))
        return 0
    except KeyboardInterrupt:
        print("Stopped by user; open capture/logging resources have been closed.")
        return 130
    except Exception as exc:
        # Friendly CLI boundary; library methods retain their original exceptions.
        print(f"ERROR: {exc}", file=sys.stderr)
        if isinstance(exc, ImportError):
            print("Install dependencies with: python -m pip install -r requirements.txt", file=sys.stderr)
        return 1
