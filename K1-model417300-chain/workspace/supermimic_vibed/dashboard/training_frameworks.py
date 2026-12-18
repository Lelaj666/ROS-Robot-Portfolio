"""Identify the code that trained a run separately from its task/data sources."""

FRAMEWORKS = (
    {"id": "ifi_booster_mimic", "label": "IFI_BOOSTER_MIMIC"},
    {"id": "supermimic", "label": "SuperMimic"},
    {"id": "robonaldo", "label": "RoboNaldo"},
    {"id": "unknown", "label": "训练框架待确认"},
)
LABELS = {item["id"]: item["label"] for item in FRAMEWORKS}
ALIASES = {"ifi": "ifi_booster_mimic", "ifi_booster_mimic": "ifi_booster_mimic",
           "supermimic": "supermimic", "supermimic_vibed": "supermimic", "robonaldo": "robonaldo"}
ROBONALDO_REFERENCES = {
    "k1_soccer_goal_shoot_stage1", "k1_soccer_goal_shoot_rightfoot_stage1",
    "k1_soccer_shoot_ppo_v4_humanoid",
}


def training_details(args, identifier=""):
    explicit = args.get("training_framework") or args.get("framework")
    backend = args.get("backend", "")
    if explicit:
        framework = ALIASES.get(str(explicit).lower().replace("-", "_"), "unknown")
    elif backend == "ifi_physx":
        framework = "ifi_booster_mimic"
    elif backend in {"robonaldo", "robonaldo_physx"}:
        framework = "robonaldo"
    elif "RoboNaldo" in str(args.get("source_run", "")).replace("\\", "/").split("/"):
        framework = "robonaldo"
    elif backend in {"", "supermimic", "supermimic_native"}:
        # Historical runs in this repository predate explicit framework metadata.
        framework = "supermimic"
    else:
        framework = "unknown"
    engine = args.get("simulation_backend") or {
        "ifi_booster_mimic": "Isaac Lab / PhysX",
        "supermimic": "Isaac Lab / Newton / MuJoCo-Warp",
    }.get(framework, "仿真后端未记录")
    method = {"rsl_rl_ppo": "RSL-RL PPO", "ppo": "PPO", "distill": "策略蒸馏",
              "supermimic": "SuperMimic 世界模型"}.get(args.get("algorithm", "supermimic" if framework == "supermimic" else ""), "训练算法未记录")
    reference = args.get("task_reference") or ("RoboNaldo" if identifier in ROBONALDO_REFERENCES else None)
    return {"training_framework": framework, "training_framework_label": LABELS[framework],
            "simulation_backend": engine, "training_method": method, "task_reference": reference,
            "training_stage": args.get("training_stage"), "training_stage_label": args.get("training_stage_label"),
            "foundation_skill": args.get("foundation_skill"), "foundation_skill_label": args.get("foundation_skill_label"),
            "soccer_rl_enabled": args.get("soccer_rl_enabled"),
            "score_units": args.get("score_units") or ("原始累计奖励" if framework == "ifi_booster_mimic" else
                                                       "归一化回报" if framework == "supermimic" else "回报单位未记录")}


def framework_options(runs):
    return [{**item, "run_count": sum(run["training_framework"] == item["id"] for run in runs)}
            for item in FRAMEWORKS if item["id"] != "unknown" or any(run["training_framework"] == "unknown" for run in runs)]
