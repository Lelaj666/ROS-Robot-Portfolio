# 在 RoboNaldo 中训练 K1 踢球

K1 沿用 G1 的训练入口和分阶段课程，使用独立的机器人、PPO 和 YAML 配置。
原始 G1 动作和此前 K1 动作保留。当前默认使用用户优化的自然摆臂 v3 动作。

## 当前训练动作：自然摆臂 v3

源文件：

```text
/workspace/supermimic_vibed/data/k1_natural_arm_swing_v3/g1__right_kick__bf0641c744bd.npz
/workspace/supermimic_vibed/data/k1_natural_arm_swing_v3/g1__right_kick__bf0641c744bd.csv
```

文件名中的 `g1__` 记录来源，实际 NPZ 已包含 K1 的 22 个关节、23 个刚体，612 帧、50 Hz。
CSV 和 NPZ 的关节动作一致。无需再次执行 G1→K1 IK。

训练文件为 `motions/k1_right_kick_natural_arm_swing_v3.npz`。转换仅按名称重排数组，
使用 Isaac FK 重新烘焙刚体字段和 COM 速度；优化后的关节位置逐帧完全保留。
全帧 FK、角度限位、速度和脚底高度检查已通过，环境加载、步进、重置也已通过。
来源与哈希见同名 `.source.json`，Isaac 检查见 `.report.json`。

```bash
python scripts/k1/prepare_motion.py \
  --input /workspace/supermimic_vibed/data/k1_natural_arm_swing_v3/g1__right_kick__bf0641c744bd.npz \
  --output motions/k1_right_kick_natural_arm_swing_v3.npz \
  --headless --device cuda:0 \
  --kit_args="--/renderer/multiGpu/enabled=false"
```

`scripts/k1/motion_defaults.py` 统一训练启动器、环境检查、评估、参考回放和浏览器界面的默认动作。
也可用各入口的 `--motion_file` 或 `--motion` 指定其他动作。
当前仍使用第一阶段平地跟踪 YAML，任务奖励为 0；从旧 K1 的 `model_2497.pt` 继续适应新动作。

## 此前旧动作的验证记录

- 原始 G1 动作通过源模型 FK 核对，再重新进行 29→22 关节的有界 IK。
- 重定向保持 612 帧、50 Hz，按骨长调整目标，并投影脚底高度。
- 使用 K1 URDF 的速度限制，逐帧角度变化最多为速度上限的 80%。
- 在 Isaac 中核对全部参考帧，并按实际关节、刚体顺序重新烘焙。
- 两个 K1 任务均已注册；五个课程均通过环境步进和重置检查。
- 32 个并行环境完成 3 次 PPO 更新、保存 checkpoint。
- 从跟踪阶段 checkpoint 切到静态球阶段完成 1 次更新，验证续训。
- 第一阶段已完成 500 次试跑，再从 `model_499.pt` 续训 1000 次，保存 `model_1498.pt`。
- `model_1498.pt` 在无随机化、从第 0 帧开始的评估中跟踪约 5.42 秒，
  在第 271 帧附近因右脚高度误差终止；尚未完成整段踢球。
- 已录制学习策略视频 `logs/k1_policy/model1498.mp4`，与参考姿态视频区分。
- 上述验证不代表策略收敛。当前继续第一阶段，未自动进入静态球训练。
- 1024 环境续训产生的 `model_1600.pt` 已再次按相同起始条件评估：
  平均首次终止时长约 5.43 秒，整段完成率仍为 0%；报告位于
  `logs/k1_validation/tracking_model1600.json`。后续应继续评估实际动作，而非仅看训练奖励。

## 环境

使用现有 `robonaldo` 环境：Python 3.11、Isaac Sim 5.1、
Isaac Lab v2.3.2、PyTorch 2.7.0+cu128、RSL-RL 3.1.2。

```bash
conda activate robonaldo
source /workspace/robonaldo-env.sh
cd /workspace/RoboNaldo
```

重定向额外使用 MuJoCo 3.3.7 做 FK，Torch 做有界 IK；训练和最终验证使用 Isaac。
本容器已安装；新环境可运行：

```bash
python -m pip install -r scripts/k1/requirements-retarget.txt
```

`robonaldo-env.sh` 是当前容器的 NVIDIA Vulkan、root 和运行目录配置。
离屏视频渲染还需要 Ubuntu 的 `libegl1`，本容器已经补齐。

## 从原始 G1 NPZ 生成 K1 动作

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

资产整理脚本默认从工作区已有 IFI 项目复制 K1 URDF、所需网格、MJCF、完整 USD 和资产许可证。
复制后模型位于
`source/whole_body_tracking/whole_body_tracking/assets/booster_k1/`。
可通过 `--description`、`--usd-bundle`、`--license` 指定其他本地来源。
资产目录由 Git 忽略；保留现有 `assets.py`，不添加 `assets/__init__.py`。

重定向所用源 G1 模型首次从
`/workspace/video2robot/third_party/GMR/assets/unitree_g1/g1_mocap_29dof.xml`
及其网格复制到项目资产目录，之后直接使用本地副本。
其他工作区可通过 `--g1-model-source` 或 `--g1-model` 指定。
IK 后端位于 `scripts/k1/retarget_backend/`，由工作区现有 MIT 许可后端适配，附带其许可证。

生成文件：

| 文件 | 用途 |
|---|---|
| `motions/right_kick.npz` | 保留的原始 G1 动作 |
| `motions/k1_right_kick_ik.npz` | 有界 IK 输出，包含名称 |
| `motions/k1_right_kick_ik.retarget.json` | 源动作哈希、模型哈希和 IK 误差 |
| `motions/k1_right_kick.npz` | Isaac 实际顺序下的 K1 训练动作 |
| `motions/k1_right_kick.report.json` | 全帧 FK、限位、速度和独立 PD 测试结果 |

最终 NPZ 包含 `fps`、`joint_pos`、`joint_vel`、`body_pos_w`、
`body_quat_w`、`body_lin_vel_w`、`body_ang_vel_w`、`joint_names` 和 `body_names`。
四元数为 wxyz；位姿属于 link frame，线速度采用 Isaac 的世界系 COM 速度约定。

## 分阶段训练

任务名：

- `Tracking-Body-Frame-Flat-K1-v0`：对应截图中的 G1 body-frame 任务。
- `Tracking-Flat-K1-v0`：对应 G1 flat 任务。

| 阶段 | K1 YAML | 续训来源 |
|---|---|---|
| 1a：平地动作跟踪 | `k1_right_kick/tracking_params.yaml` | 从头训练 |
| 1b：可选混合地形 | `k1_right_kick/tracking_mixed_params.yaml` | 稳定的 1a checkpoint |
| 2a：小范围静态球 | `k1_right_kick/task_params_1.yaml` | 稳定的跟踪 checkpoint |
| 2b：扩大静态球范围 | `k1_right_kick/task_params_2.yaml` | 2a checkpoint |
| 3：动态来球 | `k1_right_kick/task_params_3.yaml` | 2b checkpoint |

第一阶段前台命令：

```bash
python scripts/rsl_rl/train.py \
  --task Tracking-Body-Frame-Flat-K1-v0 \
  --motion_file motions/k1_right_kick_natural_arm_swing_v3.npz \
  --yaml k1_right_kick/tracking_params.yaml \
  --num_envs 128 --max_iterations 500 \
  --logger tensorboard --run_name k1_stage1 \
  --headless --device cuda:0 \
  --kit_args="--/renderer/multiGpu/enabled=false"
```

如需脱离终端运行，可使用 `python scripts/k1/launch_training.py`。
它默认以 128 个环境跑 500 次迭代，记录 PID、命令和日志路径到
`logs/k1_training/current_run.json`，并拒绝重复启动仍在运行的记录任务。

继续第一阶段时可指定来源。本次从旧动作的 `model_2497.pt` 启动优化动作的
1024 个并行环境、新增 1000 次迭代的训练：

```bash
python scripts/k1/launch_training.py \
  --num_envs 1024 --max_iterations 1000 \
  --motion_file motions/k1_right_kick_natural_arm_swing_v3.npz \
  --load_run 2026-11-06_01-15-06_k1_stage1_1024 --checkpoint model_2497.pt \
  --run_name k1_stage1_natural_arm_v3
```

已有训练运行时不要重复启动。`--max_iterations` 在续训时表示**新增迭代数**；
RSL-RL 的恢复索引会再次包含被加载的迭代标签，不能仅用 checkpoint 文件名相减计算更新次数。
K1 回合上限已设为至少 15 秒，覆盖 12.24 秒的完整参考动作。

第一阶段没有固定的收敛迭代数。当前每次 PPO 迭代采集 `1024 × 20 = 20480`
个环境转移；与其他并行环境数量的实验比较时，应同时比较采样量。
可先按 5000–10000 次迭代做实验预算，每 1000 次评估完整动作；若仍停滞，先检查
动作可行性、奖励和控制配置。旧动作单卡实测 1000 次约 29 分钟，同时可视化时会变慢。
继承的 `max_iterations=100000` 是配置上限，不代表该动作需要或保证在十万次内收敛。

后续阶段继续使用同一个入口。将 `YOUR_STAGE1_RUN` 替换为已评估的 run 目录，
将 `model_499.pt` 替换为该目录中实际的 checkpoint：

```bash
python scripts/rsl_rl/train.py \
  --task Tracking-Body-Frame-Flat-K1-v0 \
  --motion_file motions/k1_right_kick_natural_arm_swing_v3.npz \
  --yaml k1_right_kick/task_params_1.yaml \
  --resume --load_run YOUR_STAGE1_RUN --checkpoint model_499.pt \
  --noise_std 0.1 --num_envs 128 --max_iterations 1000 \
  --logger tensorboard --run_name k1_static_ball \
  --headless --device cuda:0 \
  --kit_args="--/renderer/multiGpu/enabled=false"
```

阶段 2b、3 修改 YAML 和续训来源即可。阶段推进应根据策略回放、跟踪误差和射门结果决定。
集成测试的三次更新 checkpoint 用于验证加载，不作为训练完成的证明。

## 浏览器可视化（VS Code 远程 SSH）

K1 第一阶段（`stage: tracking`）使用无球场景：不创建球刚体与球接触传感器。
球和目标输入保留原维度并置零，现有 checkpoint 可以继续加载；第二阶段及之后
（`stage: task`）恢复真实球、碰撞和接触传感器。关闭踢球奖励本身不会关闭球的物理碰撞。

已提供实时 Isaac 策略可视化，默认仅监听容器的 `127.0.0.1:8766`。
在 VS Code 当前连接容器的窗口中：

1. 打开下方的「端口 / Ports」面板。
2. 点击「转发端口 / Forward a Port」，输入 `8766`。
3. 点击该行「在浏览器中打开」。若本地端口仍是 8766，可打开 `http://localhost:8766`。
   若 VS Code 分配了其他本地端口，使用面板显示的本地地址。

界面支持暂停、继续、单步、从头播放、速度调整、视角切换和载入同一训练目录的最新模型。
顶部显示本次新增训练轮数、目标轮数、进度和预计剩余时间，直接读取训练日志并约每秒刷新。
暂停画面只暂停策略回放；后台训练轮数仍会继续更新。模型文件编号与本次新增轮数分别统计。
它展示保存模型在独立 Isaac 仿真中的实时推理；跟踪失败时会自动重置。
没有浏览器连接时会暂停物理推进，避免持续占用 GPU。

界面右上角的「参考动作」打开 `http://localhost:8766/reference`，播放当前优化动作的
完整 12.24 秒参考视频。该视频逐帧写入 NPZ 姿态，展示模型的学习目标；
主要踢腿发生在约 5.2–5.8 秒，随后收腿恢复。视频可用浏览器进度条拖动查看。
文件位于 `logs/k1_reference/k1_right_kick_natural_arm_swing_v3.mp4`，
元数据文件标记 `learned_policy_used=false`。

服务的启动信息和日志位于 `logs/k1_viewer/launch.json`、`logs/k1_viewer/viewer.log`。
需要手动重新启动时，先确认 8766 没有已有服务，再运行：

```bash
conda activate robonaldo
source /workspace/robonaldo-env.sh
cd /workspace/RoboNaldo
python scripts/k1/viewer.py \
  --checkpoint logs/rsl_rl/k1_flat/2026-11-06_02-32-21_k1_stage1_natural_arm_v3/model_2500.pt \
  --port 8766 --headless --device cuda:0 \
  --kit_args="--/renderer/multiGpu/enabled=false"
```

## 回放与检查

对实际学习策略进行固定起始帧评估：

```bash
python scripts/k1/evaluate_tracking.py \
  --checkpoint logs/rsl_rl/k1_flat/2026-11-06_02-32-21_k1_stage1_natural_arm_v3/model_2500.pt \
  --output logs/k1_validation/natural_arm_v3_tracking.json \
  --num_envs 16 --steps 650 --start_frames 0 \
  --headless --device cuda:0 \
  --kit_args="--/renderer/multiGpu/enabled=false"
```

默认关闭训练随机化，从指定参考帧初始化浮动机身和关节，然后只由策略和物理推进；
每帧不写入目标姿态。报告统计每个环境**第一次重置之前**的时长、终止原因和误差，
只有推进到参考动作末尾才记为完成。多个环境使用相同起始状态，不能据此声称跨扰动鲁棒性。
`--with_dr` 可保留训练随机化；`--start_frames 0,200,250,300` 可检查不同片段。
`--video logs/k1_policy/policy.mp4` 可录制实际策略，画面标注帧号和重置次数。
全段跟踪稳定后，再用原 `eval.py` 检查触球和射门效果。

评估会在重置后同步参考身体目标，避免首步把上一动作帧的目标误当作当前目标。

```bash
python scripts/k1/replay_motion.py --headless --device cuda:0 \
  --video logs/k1_reference/k1_right_kick_natural_arm_swing_v3.mp4 \
  --kit_args="--/renderer/multiGpu/enabled=false"
```

这是逐帧写入目标姿态的参考动作视频，画面有标签；它不是学习后策略的表现。
`prepare_motion.py` 的另一个 PD 测试开启重力、使用浮动机身，只在初始重置时写根状态。
其 `FELL` 结果与参考数据校验分开记录；动态平衡由后续 PPO 学习。

单个课程的环境检查：

```bash
python scripts/k1/check_env.py \
  --yaml k1_right_kick/task_params_3.yaml \
  --report logs/k1_validation/task_params_3.json \
  --headless --device cuda:0 \
  --kit_args="--/renderer/multiGpu/enabled=false"

python -m unittest discover -s tests -v
```

已保存策略也可以使用原来的播放入口进行有限步数的数值检查：

```bash
python scripts/rsl_rl/play.py \
  --task Tracking-Body-Frame-Flat-K1-v0 \
  --motion_file motions/k1_right_kick_natural_arm_swing_v3.npz \
  --yaml k1_right_kick/tracking_params.yaml \
  --load_run YOUR_STAGE1_RUN --checkpoint model_499.pt \
  --num_envs 4 --max_steps 50 --disable_dr --no_video \
  --headless --device cuda:0 \
  --kit_args="--/renderer/multiGpu/enabled=false"
```

播放会加载 checkpoint、导出 ONNX，再执行策略推理。已对第一阶段试跑的
`model_200.pt` 验证 50 步推理并检查导出的 ONNX 模型结构。
这项检查验证加载和执行，不代替完整动作成功率评估。

评估入口同样支持 K1，例如：

```bash
python scripts/rsl_rl/eval.py \
  --task Tracking-Body-Frame-Flat-K1-v0 \
  --motion_file motions/k1_right_kick_natural_arm_swing_v3.npz \
  --yaml k1_right_kick/tracking_params.yaml \
  --load_run YOUR_STAGE1_RUN --checkpoint model_499.pt \
  --num_envs 16 --eval_steps 500 \
  --eval_output_dir logs/k1_evaluation \
  --headless --device cuda:0 \
  --kit_args="--/renderer/multiGpu/enabled=false"
```

当前评估器主要统计触球和射门结果。第一阶段没有射门任务奖励，其毕业标准应主要看
稳定跟踪、完整动作回放和摔倒情况，而不是直接依据此处的射门成功率。

## 适配范围

`robots/k1.py` 定义浮动基座、重力、接触传感器、按电机组设置的隐式 PD 和 URDF 力矩/速度上限。
当前基线没有实现厂商的传输延迟和转矩速度曲线。

共享 MotionCommand 根据实际机器人分配关节历史，不再固定为 29。
有名称的动作会校验顺序，原始无名称 G1 NPZ 仍受支持。
K1 配置将 G1 的躯干、脚、手、肩关节名称映射到 K1，并配置 K1 动作限位、奖励、终止、
随机扰动与球接触过滤器。每次应用 YAML 后会重新应用机器人名称映射。

训练/播放入口在本仓库内适配 Isaac Lab 2.3.2 的 RSL 配置接口；
checkpoint 保存兼容 RSL-RL 3.1.2 的 logger API，未改动 Isaac Lab 或 RSL-RL 安装源码。
