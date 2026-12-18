# ⚽ K1 人形机器人右脚踢球：从数据到部署

> **model_417300.pt 专用训练链条** — 以最终已部署的 checkpoint 为终点，沿 37 段续训记录反向追溯：G1 动作数据 → G1→K1 重定向 → 自然摆臂 v3 优化 → Isaac Lab / RSL-RL 分阶段 PPO 课程 → 评估筛选 → MotionLab 部署验证。

---

## 📋 目录

- [项目简介](#项目简介)
- [全链路架构](#全链路架构)
- [技术栈与环境](#技术栈与环境)
- [数据获取与动作处理](#数据获取与动作处理)
- [训练体系](#训练体系)
- [评估与模型筛选](#评估与模型筛选)
- [部署与验证](#部署与验证)
- [项目结构](#项目结构)
- [快速开始](#快速开始)
- [关键结果](#关键结果)
- [数据边界与声明](#数据边界与声明)
- [许可证与作者](#许可证与作者)

---

## 🎯 项目简介

本项目把 Booster K1（22 自由度、浮动基座）的右脚踢球策略，从**一段参考动作**训练到**可回放验证的部署网络**，并完整保留 `数据获取 → 动作重定向 → 课程强化学习 → 评估筛选 → 部署验证` 每一步的证据链。

| 项目 | 内容 |
|------|------|
| 机器人本体 | Booster K1，22 个可动关节，浮动基座 + 重力，Isaac 隐式 PD |
| 仿真平台 | Isaac Sim 5.1 / Isaac Lab 2.3.2 / PhysX |
| 算法 | RSL-RL 3.1.2，PPO，Gym 任务 `Tracking-Body-Frame-Flat-K1-v0` |
| 参考动作 | `k1_right_kick_natural_arm_swing_v3.npz`，612 帧 / 50 Hz / 12.24 秒 |
| 训练链条 | **37 段续训**：1a(9) → 2a(5) → 2b(10) → 3a(13) |
| 最终模型 | `model_417300.pt`，SHA256 `cb920f6564e0d618e7…` |
| 部署形态 | Isaac Lab / PhysX 外部策略推理 + MotionLab WebGL 三维回放 |

**核心成果：** 构建了一条可哈希核验的具身智能开发闭环 —— 从已证实的数据起点 `right_kick.npz`（SHA256 `7bddff4e…`）出发，经过 29→22 关节有界 IK 重定向与动作优化，用 1024 并行环境的分阶段课程 PPO 训练出踢球策略，最终以固定种子批量评估筛选模型并完成部署级验证。完整动作完成率 **100%**，任务定义的目标命中率 **75%**。

---

## 🏗️ 全链路架构

```
┌───────────────────────────────────────────────────────────────────┐
│  ① 数据层                                                          │
│     right_kick.npz (G1, 29 关节 / 30 刚体, 612 帧 @ 50Hz)           │
│     来源: GVHMR + GMR 重定向结果                                    │
└───────────────────────────────┬───────────────────────────────────┘
                                ▼
┌───────────────────────────────────────────────────────────────────┐
│  ② 动作处理层                                                      │
│     prepare_assets.py      K1 URDF / 网格 / MJCF / USD 资产整理      │
│     retarget_g1_motion.py  MuJoCo FK + Torch 有界 IK (29 → 22)       │
│     supermimic_vibed       自然摆臂 v3 优化、平滑、站立修正           │
│     prepare_motion.py      按 Isaac 名称重排 + FK 重烘焙 + 全帧校验   │
│     → k1_right_kick_natural_arm_swing_v3.npz                        │
└───────────────────────────────┬───────────────────────────────────┘
                                ▼
┌───────────────────────────────────────────────────────────────────┐
│  ③ 训练层  (Isaac Lab 2.3.2 + RSL-RL 3.1.2 PPO)                     │
│     YAML 继承展开 → 1024 并行环境 → 观测/动作/奖励/终止               │
│     Actor 428 维 → [512,256,128] → 22 维关节位置目标 → 隐式 PD        │
│     课程: 1a 跟踪 → 2a 小范围静止球 → 2b 扩大范围 → 3a 动态来球      │
│     37 段 resume 续训，每段保存衔接 checkpoint 与 params 快照         │
└───────────────────────────────┬───────────────────────────────────┘
                                ▼
┌───────────────────────────────────────────────────────────────────┐
│  ④ 评估与筛选层                                                    │
│     evaluate_tracking.py  固定起始帧、关闭 DR 的策略评估               │
│     watch_training.py     约每 1000 次更新触发周期评估                 │
│     viewer.py :8766       独立 Isaac 实例的实时策略可视化               │
│     selection.status.json 触球率/命中率/手臂误差阈值筛选               │
│     → 唯一合格 checkpoint: model_417300.pt                          │
└───────────────────────────────┬───────────────────────────────────┘
                                ▼
┌───────────────────────────────────────────────────────────────────┐
│  ⑤ 部署层                                                          │
│     play.py → exported/policy-obs.onnx (含关节名/PD 增益/布局元数据)  │
│     motionlab_export.py / publish_motionlab.py / dashboard/server.py │
│     MotionLab http://127.0.0.1:8765/  WebGL 足球场三维回放            │
│     evaluation.json + browser_validation.json + 截图                  │
└───────────────────────────────────────────────────────────────────┘
```

---

## 🛠️ 技术栈与环境

| 类别 | 版本 / 选型 |
|------|-------------|
| 操作系统 / 运行方式 | Linux 容器，conda 环境 `robonaldo`，`source /workspace/robonaldo-env.sh` |
| Python | 3.11 |
| 仿真 | Isaac Sim 5.1.0、Isaac Lab 2.3.2、PhysX |
| 强化学习 | RSL-RL 3.1.2（PPO）、PyTorch 2.7.0+cu128 |
| 动作重定向 | MuJoCo 3.3.7 做 FK、Torch 做有界 IK（`scripts/k1/retarget_backend/`） |
| 训练监控 | TensorBoard、`watch_training.py`、自建浏览器 viewer |
| 可视化 / 部署 | MotionLab dashboard（ECharts / Three.js）、ONNX 导出 |
| 训练设备 | 单卡 `cuda:0`，典型 1024 并行环境（评估 64 / 浏览器 1） |

固定依赖组合见 `dependencies/`，源码版本锁定见 `dependencies/repository-revisions.json`：

| 仓库 | Revision |
|------|----------|
| `/workspace/RoboNaldo` | `9377c4f2bd55f11728e0c06df679796ee7bf4a4c` |
| `/workspace/supermimic_vibed` | `ee0608f917d08a591356b9bdc7d94bd949157341` |
| `/workspace/IsaacLab-2.3.2` | `37ddf626871758333d6ed89cf64ad702aef127d0` |

> 训练/播放入口针对上述固定版本组合编写，未改动 Isaac Lab 或 RSL-RL 安装源码；`robonaldo-env.sh` 是容器的 NVIDIA Vulkan、root 与运行目录配置，离屏渲染另需 `libegl1`。

---

## 📦 数据获取与动作处理

### 1. 数据起点

`workspace/datasets/Motion Dataset/Unitree G1/right_kick.npz` 是**当前能以哈希核实的数据起点**（SHA256 `7bddff4e9339349b1fb7522a293dd89b457a8a55409871e94b01910cbcdfaba2`），同时保留于 `workspace/RoboNaldo/motions/right_kick.npz`。

| 字段 | 规格 |
|------|------|
| 来源 | GVHMR + GMR 重定向结果（`motion.npz` 条目） |
| 帧数 / 频率 | 612 帧 / 50 Hz / 12.24 秒 |
| `joint_pos` / `joint_vel` | `(612, 29)`，G1 29 关节 |
| `body_pos_w` / `*_vel_w` | `(612, 30, 3)` |
| `body_quat_w` | `(612, 30, 4)`，`wxyz` |

主要踢腿发生在约 **5.2–5.8 秒**，随后收腿恢复。原参考说明记载其来自 GVHMR + GMR，但工作区现有证据**未确认**对应的原始人体视频和人体重建文件，因此本包没有把本地 `video2robot` 视频工程冒充为这一动作的来源。

### 2. G1 → K1 有界 IK 重定向

```bash
python scripts/k1/prepare_assets.py
python scripts/k1/retarget_g1_motion.py \
  --input motions/right_kick.npz \
  --output motions/k1_right_kick_ik.npz \
  --device cuda:0

python scripts/k1/prepare_motion.py \
  --input motions/k1_right_kick_ik.npz \
  --output motions/k1_right_kick.npz \
  --headless --device cuda:0 \
  --kit_args="--/renderer/multiGpu/enabled=false"
```

- 资产整理脚本从 `workspace/IFI_BOOSTER_MIMIC` 复制 K1 URDF、网格、MJCF、USD 与许可证；源 G1 模型来自 `workspace/video2robot/third_party/GMR/assets/unitree_g1/g1_mocap_29dof.xml`
- 先用源模型 FK 核对原始动作，再做 **29 → 22 关节**有界 IK：按骨长调整目标、投影脚底高度，逐帧角度变化限制为速度上限的 80%
- 重定向保持 612 帧 / 50 Hz，在 Isaac 中按实际关节、刚体顺序重新烘焙

`motions/k1_right_kick_ik.retarget.json` 记录的关键指标：

| 指标 | 值 |
|------|-----|
| 根缩放 `root_scale` | 0.6967 |
| 位置 RMSE | 0.0241 m |
| 脚位置 RMSE | 0.00175 m |
| 手位置 RMSE | 0.01485 m |
| 最大位置误差 | 0.1208 m |
| 最大关节速度 | 14.4 rad/s |
| 最小脚底高度 | 0.002 m |
| 源 FK 最大位置误差 | 5.16e-7 m |

生成物：`right_kick.npz`（源）→ `k1_right_kick_ik.npz` + `.retarget.json` → `k1_right_kick.npz` + `.report.json`（全帧 FK、限位、速度、独立 PD 测试）。

### 3. 自然摆臂 v3 与最终训练动作

当前训练动作来自 `workspace/supermimic_vibed/data/k1_natural_arm_swing_v3/` 的优化结果，经 `prepare_motion.py` 转换：

```bash
python scripts/k1/prepare_motion.py \
  --input /workspace/supermimic_vibed/data/k1_natural_arm_swing_v3/g1__right_kick__bf0641c744bd.npz \
  --output motions/k1_right_kick_natural_arm_swing_v3.npz \
  --headless --device cuda:0 \
  --kit_args="--/renderer/multiGpu/enabled=false"
```

转换**仅按名称重排数组**，用 Isaac FK 重新烘焙刚体字段与 COM 速度，不做 IK 或平滑；优化后的关节位置逐帧完全保留（root 最大差 `1.19e-7` m，CSV/NPZ 关节最大差 `5.95e-8` rad）。全帧 FK、角度限位、速度和脚底高度检查，以及环境加载、步进、重置均已通过。

### 4. 训练 NPZ 数据结构

| 数组 | 形状 | 含义 |
|------|------|------|
| `fps` | `(1,)`，50 | 参考动作采样频率 |
| `joint_pos` / `joint_vel` | `(612, 22)` | 关节角 / 角速度 |
| `body_pos_w` | `(612, 23, 3)` | 刚体世界坐标位置 |
| `body_quat_w` | `(612, 23, 4)` | 刚体姿态，wxyz |
| `body_lin_vel_w` / `body_ang_vel_w` | `(612, 23, 3)` | 世界系 COM 线速度 / 角速度 |
| `joint_names` / `body_names` | `(22,)` / `(23,)` | 必须与 Isaac 解析顺序一致 |

`scripts/k1/motion_defaults.py` 统一训练启动器、环境检查、评估、参考回放和浏览器界面的默认动作。

---

## 🧠 训练体系

### 任务注册与配置继承

```text
Tracking-Body-Frame-Flat-K1-v0
  环境类：K1FlatBodyFrameEnvCfg
    继承 TrackingWorldPosEnvCfg → TrackingEnvCfg
  算法类：K1FlatPPORunnerCfg
    继承 G1FlatPPORunnerCfg
```

K1 复用通用算法与任务结构，机器人本体由 `robots/k1.py` 替换（浮动基座、重力、接触传感器、按电机组设置的隐式 PD、URDF 力矩/速度上限）。共享 `MotionCommand` 按实际机器人分配关节历史，不再固定为 29。

YAML 根目录 `source/whole_body_tracking/whole_body_tracking/tasks/tracking/yaml/`，采用 `inherited_params.update(params)` 的**顶层覆盖**，子文件定义 `reward_overrides` 会整体替换父文件该键：

```text
k1_right_kick/tracking_legs_params.yaml   1a 腿部/脚部跟踪与平滑奖励
  inherits: k1_right_kick/tracking_params.yaml
    inherits: right_kick/tracking_params.yaml

k1_right_kick/task_legs_params_1.yaml     2a 实际选择的预设
  inherits: k1_right_kick/task_params_1.yaml   K1 球位置/范围/右脚名称
    inherits: right_kick/task_params_1.yaml
```

`weight` 直接设定最终权重，`weight_scale` 为「倍率 × 类别权重」，二者不可同时写。每次运行保存 `params/task_params.yaml`（已展开继承）、`params/env.yaml`（最终环境配置）、`params/agent.yaml`（算法配置）三份快照，复现应以快照为准。

### 观测、动作与控制频率

```text
参考 NPZ + 当前机器人物理状态 → 观测 → 策略网络 → 22 维动作
  → 缩放与偏置 → 关节位置目标 → Isaac 隐式 PD 与物理积分
  → 新状态、奖励、终止信号 → PPO 更新

q_target = clamp(q_default + scale * action, joint_lower_limit, joint_upper_limit)
```

| 项目 | 值 |
|------|-----|
| Actor 输入 / Critic 输入 | 428 维 / 569 维（`ObservationsBodyFrameCfg`） |
| 网络隐藏层 | `[512, 256, 128]`，`elu`，Actor 输出 22 维 |
| 物理步长 | `dt = 0.005 s` → 200 Hz |
| `decimation` | 4 → 策略控制 50 Hz（0.02 s） |
| 回合上限 | ≥ 15 秒（覆盖 12.24 秒完整动作） |
| 隐式 PD | `tau ≈ Kp*(q_target - q) - Kd*q_dot`，由物理求解器约束 |

### PPO 超参数

| 参数 | 值 | 参数 | 值 |
|------|-----|------|-----|
| `num_steps_per_env` | 20 | `learning_rate` | 5e-5（`adaptive`） |
| Actor / Critic | `[512,256,128]` | `clip_param` | 0.2 |
| `num_learning_epochs` | 5 | `gamma` / `lam` | 0.99 / 0.95 |
| `num_mini_batches` | 4 | `entropy_coef` | 0.002 |
| `desired_kl` | 0.01 | `max_grad_norm` | 1.0 |
| `save_interval` | 100 | `policy.init_noise_std` | 0.3 |

一次迭代采集 `1024 × 20 = 20480` 条状态转移，进行 `5 × 4 = 20` 次小批量优化；恢复训练会读入优化器状态与已学噪声，`--max_iterations` 表示**新增迭代数**。检查点文件名中的迭代标签按 `起始标签 + 新增迭代 - 1` 计算。

### 分阶段课程

| 阶段 | 目的 | K1 YAML | 关键差异 |
|------|------|---------|----------|
| 1a | 平地动作跟踪先验 | `tracking_legs_params.yaml` | `stage: tracking`，不生成球/接触传感器，任务奖励 0，全动作范围采样起点 |
| 2a | 小范围静止球适应 | `task_legs_params_1.yaml` | `stage: task`，生成真实球，`goal_weight 0.8` / `reg_weight 0.2`，起始采样收窄到前 5% |
| 2b | 扩大静止球范围、定点射门 | `task_params_2.yaml` 系列 | 球初始范围扩大，抬球/滞空/精度专项，固定 2.5m、3.5m 目标 |
| 3 / 3a | 动态来球、课程化适应 | `task_params_3.yaml` / 3a 系列 | 慢速球 → 随机目标 → 抖动稳定性 → 近/中/远/1m 移动球课程 → 原速桥接 → 关节清理 → 手臂动作惩罚 |

两阶段共同专项设置：`motion_leg_joint_pos.weight 2.0`（std 0.35 rad）、`motion_feet_pos.weight 2.0`（std 0.1 m）、`joint_target_rate_l2.weight -0.5`、关闭 `arm_default_pose`。球为 Isaac 原生球体，半径 0.115 m、质量 0.41 kg；2a `env.yaml` 快照中 `error_ball_to_target.weight 16.0`、`robot_ball_contact.weight 4.0`、`ball_velocity.weight ≈ 0.32`。

### 37 段续训链条

| 阶段组 | 段数 | 起止衔接模型 | 代表 run |
|--------|------|--------------|----------|
| 1a | 9 | `model_499.pt` → `model_33791.pt` | `2026-11-06_09-30-30_k1_stage1_30000` |
| 2a | 5 | `model_63790.pt` → `model_134800.pt` | `2026-11-17_07-26-34_k1_stage2a_goal_power_5p5m_24998` |
| 2b | 10 | `model_66900.pt` → `model_176800.pt` | `2026-11-19_01-54-57_k1_stage2b_goal_power_wide_5p5m_50000` |
| 3a | 13 | `model_185300.pt` → **`model_417300.pt`** | `2026-12-11_01-23-20_k1_stage3a_arm_action_penalty_10000` |

链条不是四个独立训练目录：存在多次续训，以及 2b 之后返回 2a 调整力量的过程。完整 37 行（`order, stage_group, run, inherited_checkpoint, parent_run, parent_checkpoint, sha256`）见 [`training_chain.csv`](training_chain.csv) 与 [`训练链条.md`](训练链条.md)；`extraction_validation.json` 记录 **37 个 checkpoint、21 条可哈希验证的来源边、1255 个原始提取文件、约 5.92 GB 原始载荷**。

典型启动命令：

```bash
conda activate robonaldo
source /workspace/robonaldo-env.sh
cd /workspace/RoboNaldo

python scripts/k1/launch_training.py \
  --yaml k1_right_kick/task_legs_params_1.yaml \
  --motion_file /workspace/RoboNaldo/motions/k1_right_kick_natural_arm_swing_v3.npz \
  --curriculum_stage 2a \
  --num_envs 1024 --max_iterations 30000 --total_update_target 30000 \
  --run_name k1_stage2a_static_ball_30000 \
  --device cuda:0 \
  --load_run 2026-11-06_09-30-30_k1_stage1_30000 \
  --checkpoint model_33791.pt
```

包装脚本自动补齐任务名、TensorBoard、headless 与 `--resume`，记录 PID、日志、动作文件 SHA256 和训练目标，并拒绝重复启动。`scripts/rsl_rl/train.py` 是真正的入口；`scripts/k1/launch_stage3a_curriculum.py` 等脚本对应 3a 各课程段。

---

## 📊 评估与模型筛选

| 工具 | 用途 |
|------|------|
| `scripts/k1/evaluate_tracking.py` | 固定起始帧、默认关闭训练随机化，统计首次重置前时长、终止原因与误差；`--with_dr` 保留扰动，`--video` 录制策略 |
| `scripts/k1/watch_training.py` | 约每 1000 次更新触发独立评估 |
| `scripts/k1/viewer.py` | 独立 Isaac 实例实时策略可视化，`127.0.0.1:8766`，支持暂停/单步/视角/参考动作回放 |
| `scripts/rsl_rl/play.py` / `eval.py` | 有限步数值检查、触球与射门结果统计 |
| TensorBoard | `events.out.tfevents.*` 训练曲线 |

评估口径：默认从参考动作指定帧初始化浮动机身与关节，之后**只由策略和物理推进**，每帧不写入目标姿态；只有推进到动作末尾才记为完成。多环境使用相同起始状态，不能据此声称跨扰动鲁棒性。

### 最终模型筛选（2026-12-11）

`outputs/stage3a_arm_action_penalty_20261211/selection.status.json` 的验收阈值：

| 指标 | 阈值 | `model_417300.pt` 实测 |
|------|------|------------------------|
| 注册触球率 | ≥ 0.8 | 0.859375 |
| 目标命中率 | ≥ 0.7 | 0.75 |
| 手臂关节 MAE 下降 | ≥ 0.15 | 1.3016 → 0.7005 rad |
| 手臂限位率下降 | ≥ 0.25 | 0.4394 → 0.3097 |

该段 6 个候选检查点中**仅 `model_417300.pt` 通过筛选**（`qualified_arm_improvement`）。2026-12-15 自然摆臂续训的 4 个检查点全部 `qualified: false`，`selection_reason: source_retained`，因此已选网络未被替换。筛选限定为 64 环境、seed 123，数值筛选还需人工视觉复核。

---

## 🚀 部署与验证

### ONNX 导出

真实机器人部署需先导出 ONNX 策略：导出器写出 `policy-obs.onnx`，内嵌关节名称、PD 增益、默认姿态、观测/动作布局与 motion anchor 元数据，供 [RoboNaldo_Deploy](https://github.com/OpenDriveLab/RoboNaldo_Deploy) 使用。

| 时机 | 输出 |
|------|------|
| W&B 训练（`--logger wandb`） | 每次保存 `model_*.pt` 时生成 `<run_folder>/<run_name>.onnx` |
| `play.py` 播放 | `<checkpoint_folder>/exported/policy-obs.onnx` |

### MotionLab 适配器

`motionlab_export.py`、`evaluate_tracking.py`、`publish_motionlab.py` 与 `supermimic_vibed/dashboard/server.py` 组成适配链路：在 RoboNaldo 的 Isaac Lab / PhysX 环境加载网络执行推理，**导出真实物理状态**供 MotionLab 三维回放，网络未转换成浏览器内模型。保留训练时足球、球门与动力学配置；球场背景线属于显示层，世界坐标整体绕 Z 轴旋转 -90°，关节角不变。

- 服务：`http://127.0.0.1:8765/`
- 默认任务：`robonaldo_k1_right_kick_417300_deploy_20261216`
- 界面入口：VS Code 按 F1 →「MotionLab: 打开完整界面」→ 选择「K1 · 右脚踢球网络 417300 · 足球场部署验证」

```
/?run=robonaldo_k1_right_kick_417300_deploy_20261216&clip=k1_right_kick&checkpoint=ckpt_417300.pt&scene=football&view=iso&autoplay=1
```

重新注册已选网络（在 dashboard Python 环境执行，会把原 64 环境录制中的 env 0 回放重新发布）：

```bash
/workspace/supermimic_vibed/.runtime/isaaclab3/bin/python /workspace/RoboNaldo/scripts/k1/publish_motionlab.py
```

### 批量验收指标

`outputs/motionlab_right_kick_deploy_20261216/evaluation.json`：64 环境、seed 123、第 0 帧起、每环境 650 步、`control_dt 0.02`、关闭域随机化。

| 指标 | 结果 |
|------|------|
| 完整动作完成率 | **100%**（平均时长 12.24 s，612 帧） |
| 任务定义目标命中率 | **75%** |
| 启发式注册触球率 | 85.9375% |
| 接触力历史检测足部触球 | 100% |
| 接触力当前采样检测率 | 26.5625%（口径不同，不可与历史检测混用） |
| 抬球成功率 / 瞄准抬球率 | 100% / 96.875% |
| 滞空进门成功率 | 85.9375% |

浏览器验证（`browser_validation.json`）：612 帧、50 Hz、22 关节，足球与机器人轨迹长度一致，WebGL 画面加载正常，无页面脚本错误；截图 `motionlab_football.png`。平台单环境复跑（`platform_rerun_validation.json`）：`goal_success: true`、峰值球速 **5.93 m/s**、出球方向误差 **0.44°**、12.24 秒完成整段动作；单次轨迹不等同于批量成功率。

独立评估复现示例：

```bash
cd /workspace/RoboNaldo
python scripts/k1/evaluate_tracking.py \
  --checkpoint logs/rsl_rl/k1_flat/2026-12-11_01-23-20_k1_stage3a_arm_action_penalty_10000/model_417300.pt \
  --motion motions/k1_right_kick_natural_arm_swing_v3.npz \
  --yaml logs/rsl_rl/k1_flat/2026-12-11_01-23-20_k1_stage3a_arm_action_penalty_10000/params/task_params.yaml \
  --num_envs 64 --steps 650 --start_frames 0 \
  --output outputs/model417300_recheck.json --headless --device cuda:0
```

---

## 📁 项目结构

```text
K1-model417300-chain/
├── README.md                              本文件
├── README_提取说明.md                      原始提取包说明与边界
├── 训练链条.md / training_chain.csv        37 段续训表
├── training_chain.json                    结构化链条数据
├── file_manifest.json                     每个提取文件的来源、用途和哈希
├── SHA256SUMS.txt                         原始包校验和
├── extraction_validation.json              继承关系与来源核验结果
├── dependencies/                           conda 包清单、仓库 revision
└── workspace/                             保留原工作区相对目录
    ├── datasets/Motion Dataset/Unitree G1/  right_kick.npz 数据起点
    ├── RoboNaldo/
    │   ├── docs/                           训练/配置/奖励参考文档
    │   ├── scripts/k1/                    重定向、启动、评估、筛选、发布脚本
    │   ├── scripts/rsl_rl/                train / play / eval 入口
    │   ├── source/whole_body_tracking/    Isaac Lab extension 与 K1 配置
    │   ├── motions/                       源动作、IK 结果、v3 训练 NPZ 与报告
    │   └── outputs/                       筛选记录、3a 课程 YAML、部署验证文件
    ├── supermimic_vibed/                   v3 数据、dashboard、MotionLab 服务
    ├── IFI_BOOSTER_MIMIC/                  K1 模型资产与 motionlab 录制脚本
    ├── video2robot/third_party/GMR/        G1 29dof 描述文件与网格
    ├── IsaacLab-2.3.2/VERSION
    ├── miniforge3/                         环境路径记录
    ├── robonaldo-env.sh / *constraints.txt
    └── nvidia_egl_vulkan_icd.json
```

---

## 🔧 快速开始

> 本仓库是**提取与证据包**，不是开箱即用的训练镜像：原始包中的 Python / Isaac 二进制运行环境（数十 GB）未再次打包，日志与 checkpoint 权重因 GitHub 单文件 100MB 限制未随仓库上传。以下为在已有兼容环境中查阅与复现验证的步骤。

```bash
# 1. 环境
conda activate robonaldo
source /workspace/robonaldo-env.sh
cd /workspace/RoboNaldo

# 2. 依赖（Isaac Lab Python 环境内）
python -m pip install -e source/whole_body_tracking
python -m pip install "rsl-rl-lib==3.1.2"

# 3. 环境自检
python scripts/k1/check_env.py \
  --yaml k1_right_kick/task_params_3.yaml \
  --report logs/k1_validation/task_params_3.json \
  --headless --device cuda:0

# 4. 用已选 checkpoint 做独立评估（命令见「部署与验证」）
# 5. 注册 MotionLab 回放（命令见「部署与验证」）
```

数据/动作已随包提供，**无需重新执行 G1→K1 重定向**；本包目录清单已筛选为单动作，重新处理时应从保存的单动作输入开始，避免历史批处理脚本扫描其它完整动作库。迁移运行时先配置兼容的 Linux/NVIDIA/Isaac 环境，再将 `workspace/` 映射到目标工作区并调整保存的 `/workspace/...` 路径，不要直接覆盖正在使用的完整工作区。

---

## 🏆 关键结果

| 类别 | 结果 |
|------|------|
| 链条完整性 | 37 段续训、37 个衔接 checkpoint、21 条 SHA256 可验证来源边、`warnings: []` |
| 动作质量 | 612 帧 / 50 Hz / 22 关节；IK 脚位置 RMSE 0.00175 m；v3 关节轨迹逐帧完全保留 |
| 训练规模 | 1024 并行环境、每迭代 20480 条转移、约 5.92 GB 原始训练载荷 |
| 最终筛选 | 6 个候选中唯一 `qualified: true`；手臂 MAE 由 1.3016 降至 0.7005 rad |
| 批量验收 | 完成率 100%、目标命中率 75%、注册触球率 85.94% |
| 浏览器验证 | 612 帧、22 关节、球与机器人轨迹一致、无脚本错误 |

---

## ⚠️ 数据边界与声明

1. **范围**：仅保留 `right_kick` 单动作与通向 `model_417300.pt` 的实际继承链。论文版 1a、左脚训练、多技能蒸馏、未被继承的训练分支、其它动作数据、自动保存的非衔接模型、417300 之后的训练权重均未纳入。
2. **来源**：最早两段未找到原始启动 JSON，其继承关系由原始训练日志中的模型加载路径、第 0 轮记录、参数快照及模型文件确认，**没有伪造原始启动记录**；有来源检查点哈希的边已核对。
3. **复现性**：保存的当前源码与历史源码快照分别保留，未宣称当前源码逐字等同于每个历史时点；**未重新训练，也不承诺随机训练可逐位复现模型**。
4. **GitHub 版本差异**：`workspace/RoboNaldo/logs/`（约 5.4GB，含 20 个 >100MB 的 TensorBoard / 文本日志）、全部 `model_*.pt` 权重与几十 GB 的 Python/Isaac 二进制环境未随仓库上传，通过 `.gitignore` 排除；仓库保留的是链条记录、配置快照、源码、脚本、评估结果与部署验证文件。因此 `file_manifest.json` 与 `SHA256SUMS.txt` 记录的是**完整原始提取包**（1255 个文件），与仓库内容不完全对应。
5. **验收边界**：结果仅覆盖原训练任务配置与固定 seed 123；未测试新增障碍任务或真实机器人。批量 64 环境录制与平台单环境复跑的随机轨迹不同，不可混用成功率。少量通用模块同时含其他机器人/功能定义，为当前代码导入所需，保留原样。

---

## 📄 许可证与作者

本项目代码与文档仅供学习与研究使用；第三方组件（RoboNaldo、Isaac Lab、BeyondMimic、RSL-RL、GMR、IFI_BOOSTER_MIMIC 等）遵循各自原有许可证，见目录内 `LICENSE` / `LICENCE` 文件。

**lelaj** | Robotics & AI Engineer

- Email：lelaj666@gmail.com
- GitHub：[github.com/Lelaj666](https://github.com/lelaj666)

---

## 🙏 致谢

- [RoboNaldo](https://github.com/OpenDriveLab/RoboNaldo_Deploy)（OpenDriveLab，CoRL 2026 Oral）— 训练框架与分阶段课程
- [Isaac Lab](https://github.com/isaac-sim/IsaacLab) / [BeyondMimic](https://github.com/HybridRobotics/whole_body_tracking) / [RSL-RL](https://github.com/leggedrobotics/rsl_rl) — 仿真与强化学习基础
- GVHMR + [GMR](https://github.com/YanjieZe/GMR) — 参考动作重定向来源
- IFI_BOOSTER_MIMIC / MotionLab — K1 资产、动作优化与部署回放界面
