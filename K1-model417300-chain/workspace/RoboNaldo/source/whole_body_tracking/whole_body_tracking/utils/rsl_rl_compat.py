"""Compatibility for the project's Isaac Lab 2.3.2 / RSL-RL 3.x baseline."""

from packaging.version import Version
import math


def override_resume_learning_rate(runner, learning_rate):
    """Explicitly update Adam after load_state_dict restores checkpoint groups."""
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError('Resume learning rate must be finite and positive')
    runner.alg.learning_rate = learning_rate
    for group in runner.alg.optimizer.param_groups:
        group['lr'] = learning_rate


def handle_deprecated_rsl_rl_cfg(cfg, installed_version):
    from isaaclab_rl import rsl_rl

    converter = getattr(rsl_rl, "handle_deprecated_rsl_rl_cfg", None)
    if converter is not None:
        return converter(cfg, installed_version)
    if Version(installed_version).major == 3:
        # Isaac Lab 2.3.2 already emits the native RSL-RL 3.x policy/algorithm schema.
        return cfg
    raise RuntimeError("This Isaac Lab version requires rsl-rl-lib==3.1.2 for RoboNaldo.")
