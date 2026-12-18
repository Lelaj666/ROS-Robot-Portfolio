"""Shared active K1 reference for training, evaluation, replay and the viewer."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MOTION = ROOT / "motions/k1_right_kick_natural_arm_swing_v3.npz"
