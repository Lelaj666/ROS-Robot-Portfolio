from isaaclab.utils import configclass

from whole_body_tracking.tasks.tracking.config.g1.agents.rsl_rl_ppo_cfg import G1FlatPPORunnerCfg


@configclass
class K1FlatPPORunnerCfg(G1FlatPPORunnerCfg):
    experiment_name = "k1_flat"
    save_interval = 100
    policy = G1FlatPPORunnerCfg().policy.replace(init_noise_std=0.3)
