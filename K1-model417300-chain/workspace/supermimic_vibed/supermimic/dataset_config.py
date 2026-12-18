"""Dataset selection shared by import, monitoring, and the local dashboard."""

import json
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = json.loads((ROOT / "configs/datasets.json").read_text())
DEFAULT_RUN = SETTINGS["default_training_run"]
EXCLUDED_SOURCE_DIRECTORIES = tuple(SETTINGS.get("excluded_source_directories", []))
for prefix in EXCLUDED_SOURCE_DIRECTORIES:
    if PurePosixPath(prefix).is_absolute() or ".." in PurePosixPath(prefix).parts:
        raise ValueError(f"Excluded dataset prefix must be relative: {prefix}")


def excluded_source(path, dataset_root):
    relative = Path(path).resolve().relative_to(Path(dataset_root).resolve())
    return any(relative.parts[:len(PurePosixPath(prefix).parts)] == PurePosixPath(prefix).parts
               for prefix in EXCLUDED_SOURCE_DIRECTORIES)
