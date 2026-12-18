"""Readable training names and recorded start times for the local dashboard."""

from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import re

from dashboard.training_frameworks import training_details


# Current training records use Beijing time (UTC+08:00); no tzdata dependency.
SHANGHAI = timezone(timedelta(hours=8), name="Asia/Shanghai")
RUN_NAMES = {
    "ifi_k1_kick_video012": "K1 · 视频012踢球模仿（IFI）",
    "ifi_k1_motionlab_all": "K1 · 全动作库训练（IFI）",
    "k1_datasets_no_omnicontact": "K1 · 25动作基础训练",
    "k1_distill_stage1": "K1 · 动作蒸馏 · 第一阶段",
    "k1_ppo_all75": "K1 · 75动作混合训练（PPO）",
    "k1_recovery_humanup_discovery": "K1 · 自主起身探索 · 第一版",
    "k1_recovery_humanup_discovery_v2": "K1 · 自主起身探索 · 第二版",
    "k1_recovery_native_v2": "K1 · 原生起身训练 · 第二版",
    "k1_recovery_native_v3_rehearsal": "K1 · 原生起身训练 · 第三版复习",
    "k1_recovery_standfirst_lr3e7": "K1 · 先站稳再起身 · 低学习率",
    "k1_soccer_dribble_ppo_v2": "K1 · 带球训练 · 第二版",
    "k1_soccer_dribble_ppo_v3_humanoid": "K1 · 带球训练 · 第三版人形约束",
    "k1_soccer_dribble_ppo_v4_humanoid": "K1 · 带球训练 · 第四版人形约束",
    "k1_soccer_goal_shoot_rightfoot_stage1": "K1 · 右脚射门先验 · 第一阶段",
    "k1_soccer_goal_shoot_stage1": "K1 · 射门动作先验 · 第一阶段",
    "k1_soccer_kick_ppo_v3_balance": "K1 · 踢球训练 · 第三版平衡强化",
    "k1_soccer_kick_ppo_v4_humanoid": "K1 · 踢球训练 · 第四版人形约束",
    "k1_soccer_pass_ppo_v2": "K1 · 传球训练 · 第二版",
    "k1_soccer_pass_ppo_v4_humanoid": "K1 · 传球训练 · 第四版人形约束",
    "k1_soccer_shoot_ppo_v4_humanoid": "K1 · 射门训练 · 第四版人形约束",
}


def load_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def run_name(identifier, args):
    if args.get("display_name"):
        return args["display_name"]
    if identifier in RUN_NAMES:
        return RUN_NAMES[identifier]
    skill = {"kick": "踢球", "pass": "传球", "shoot": "射门", "dribble": "带球"}.get(args.get("soccer_skill"))
    task = {"recovery_native": "原生起身", "recovery_humanup": "自主起身探索",
            "football_kick": "踢球", "tracking": "动作跟踪"}.get(args.get("task"), "动作模仿")
    if args.get("algorithm") == "distill":
        task = "动作蒸馏"
    name = f"K1 · {skill or task}训练"
    version = re.search(r"(?:^|_)v(\d+)(?:_|$)", identifier)
    if version:
        name += f" · 第{version[1]}版"
    if args.get("motion_count"):
        name += f" · {args['motion_count']}动作"
    return name


def start_time(folder, args):
    """Use recorded launch metadata; never mistake file import time for training."""
    launch = load_json(folder / "launch.json")
    try:
        timestamp = float(launch.get("started_unix", 0))
        if math.isfinite(timestamp) and timestamp > 0:
            return timestamp
    except (TypeError, ValueError):
        pass

    # Imported IFI runs may omit their start time in MotionLab's launch.json.
    # Only use the original job metadata when it identifies this exact run.
    if args.get("backend") == "ifi_physx" and args.get("ifi_root") and args.get("source_run"):
        job = load_json(Path(args["ifi_root"]) / "outputs/k1_kick_training/job.json")
        if job.get("run_dir") == args["source_run"]:
            try:
                started = datetime.fromisoformat(job["started_at"])
                if started.tzinfo is not None:
                    return started.timestamp()
            except (KeyError, TypeError, ValueError, OverflowError):
                pass
    return None


def run_presentation(folder, args):
    name = run_name(folder.name, args)
    training = training_details(args, folder.name)
    prepared = args.get("prepared_only", False)
    started = None if prepared else start_time(folder, args)
    started_at = datetime.fromtimestamp(started, SHANGHAI).strftime("%Y-%m-%d %H:%M") if started else None
    time_label = "排队待训练" if args.get("queue_state") == "queued" else "参考库（未训练）" if prepared else f"{started_at} 开始" if started_at else "开始时间未记录"
    return {**training, "display_name": name, "started_unix": started, "started_at": started_at,
            "timezone": "Asia/Shanghai", "display_label": f"{training['training_framework_label']} · {name} · {time_label}"}
