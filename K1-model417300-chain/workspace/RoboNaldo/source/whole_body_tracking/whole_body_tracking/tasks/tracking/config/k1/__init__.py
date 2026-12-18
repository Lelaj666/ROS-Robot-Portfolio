import gymnasium as gym

from . import agents, flat_env_cfg

for task_id, env_cfg in (
    ("Tracking-Flat-K1-v0", flat_env_cfg.K1FlatEnvCfg),
    ("Tracking-Body-Frame-Flat-K1-v0", flat_env_cfg.K1FlatBodyFrameEnvCfg),
):
    gym.register(
        id=task_id, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
        kwargs={"env_cfg_entry_point": env_cfg,
                "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:K1FlatPPORunnerCfg"},
    )
