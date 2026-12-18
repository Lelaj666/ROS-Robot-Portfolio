# K1 踢球训练：命令、配置与源码阅读指南

> 本文记录 2026-11-09 的历史实验，其中第一阶段无球、第二阶段“当前运行”等描述
> 不代表 2026-11-17 的有球 1a 实验。当前训练的完整命令与学习教程请阅读
> [K1 有球 1a 学习指南](k1_stage1a_learning_cn.md)。

本文依据 `/workspace/RoboNaldo` 的本地源码、两个阶段的启动记录和运行时配置快照整理。
核对日期为 2026-11-09。阅读文档不会改变当前训练；下面的启动命令供学习和以后复现使用，
当前第二阶段已经在运行，无需再次启动。

## 1. 先认识当前训练的组成

| 项目 | 当前选择 |
| --- | --- |
| 项目目录 | `/workspace/RoboNaldo` |
| Python 环境 | `/workspace/miniforge3/envs/robonaldo/bin/python`，Python 3.11 |
| 仿真平台 | Isaac Sim 5.1、Isaac Lab 2.3.2 |
| 算法库 | RSL-RL 3.1.2，PPO |
| Gym 任务 | `Tracking-Body-Frame-Flat-K1-v0` |
| 机器人 | Booster K1，22 个可动关节，浮动基座 |
| 训练参考动作 | `/workspace/RoboNaldo/motions/k1_right_kick_natural_arm_swing_v3.npz` |
| 并行环境 | 1024 |
| 训练设备 | `cuda:0` |
| 当前课程 | 第二阶段 2a，小范围静止球适应 |

第一阶段学会在物理仿真中跟踪优化后的踢球参考动作，场景不生成球。第二阶段沿用
第一阶段模型与优化器，生成真实球刚体，加入触球、球速与目标相关奖励，学习把动作用于踢球。

```mermaid
flowchart TD
    A[launch_training.py 记录任务并启动后台进程] --> B[scripts/rsl_rl/train.py]
    B --> C[Gym 任务注册：K1 环境与 PPO 配置]
    C --> D[Python 基础配置]
    D --> E[YAML 继承展开与运行时覆盖]
    E --> F[加载 K1 参考 NPZ，创建 Isaac 并行环境]
    F --> G[采集观测、动作、奖励和终止信号]
    G --> H[PPO 更新策略与价值网络]
    H --> G
    H --> I[保存 model_*.pt 和 params 配置快照]
    I --> J[独立评估与浏览器观看]
```

## 2. 当前第二阶段实际执行的训练命令

先进入已经配置好的环境：

```bash
conda activate robonaldo
source /workspace/robonaldo-env.sh
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
cd /workspace/RoboNaldo
```

后台记录中的训练命令如下；使用该 Conda 环境时，`python` 对应上表中的解释器：

```bash
python scripts/rsl_rl/train.py \
  --task Tracking-Body-Frame-Flat-K1-v0 \
  --motion_file /workspace/RoboNaldo/motions/k1_right_kick_natural_arm_swing_v3.npz \
  --yaml k1_right_kick/task_legs_params_1.yaml \
  --num_envs 1024 \
  --max_iterations 30000 \
  --logger tensorboard \
  --run_name k1_stage2a_static_ball_30000 \
  --headless \
  --device cuda:0 \
  --kit_args="--/renderer/multiGpu/enabled=false" \
  --resume \
  --load_run 2026-11-06_09-30-30_k1_stage1_30000 \
  --checkpoint model_33791.pt
```

| 参数 | 在当前项目中的含义 |
| --- | --- |
| `--task` | 从 Gym 注册表选择 K1 环境类和 PPO 配置类 |
| `--motion_file` | 指定网络要模仿的参考动作；这是已适配 K1 的训练文件 |
| `--yaml` | 相对任务目录 `tracking/yaml/` 的预设，也可以传绝对路径 |
| `--num_envs 1024` | 同时仿真 1024 个环境，共用策略收集数据 |
| `--max_iterations 30000` | 这次调用新增 30000 次 PPO 训练迭代 |
| `--logger tensorboard` | 写入 TensorBoard 训练曲线，无需 WandB 登录 |
| `--run_name` | 输出目录时间戳后面的名称，不改变任务本身 |
| `--headless` | 训练进程不打开本地桌面窗口；网页观看由独立实例提供 |
| `--device cuda:0` | 选择训练仿真设备；本次 PPO 配置设备也是 `cuda:0` |
| `--kit_args` | 向 Kit 传图形设置，关闭渲染器多 GPU 模式 |
| `--resume` | 启用检查点恢复，包括默认恢复优化器状态 |
| `--load_run` | `logs/rsl_rl/k1_flat/` 下的来源运行目录名 |
| `--checkpoint` | 来源目录中的检查点文件名 |

`--kit_args` 中的多 GPU 开关针对渲染器；这条命令没有启动分布式 PPO。

日常管理任务时，用项目包装脚本启动上述训练更方便：

```bash
python scripts/k1/launch_training.py \
  --yaml k1_right_kick/task_legs_params_1.yaml \
  --motion_file /workspace/RoboNaldo/motions/k1_right_kick_natural_arm_swing_v3.npz \
  --curriculum_stage 2a \
  --num_envs 1024 \
  --max_iterations 30000 \
  --total_update_target 30000 \
  --run_name k1_stage2a_static_ball_30000 \
  --device cuda:0 \
  --load_run 2026-11-06_09-30-30_k1_stage1_30000 \
  --checkpoint model_33791.pt
```

这个包装脚本自动补上任务名、TensorBoard、headless 和 `--resume` 等参数，
记录 PID、日志、动作文件 SHA256 和训练目标，并拒绝重复启动已经记录的训练进程。
它会启动真正的 `train.py`；周期评估和网页服务由另外的脚本负责启动。

实际记录：[current_run.json](/workspace/RoboNaldo/logs/k1_training/current_run.json)。

## 3. 第一阶段怎样启动，和当前第二阶段有什么区别

以下是用当前第一阶段配置从头训练的新实验模板，方便学习命令结构：

```bash
python scripts/k1/launch_training.py \
  --yaml k1_right_kick/tracking_legs_params.yaml \
  --motion_file /workspace/RoboNaldo/motions/k1_right_kick_natural_arm_swing_v3.npz \
  --curriculum_stage 1a \
  --num_envs 1024 \
  --max_iterations 30000 \
  --total_update_target 30000 \
  --run_name k1_stage1_from_scratch \
  --device cuda:0
```

已完成的第一阶段历史上分段续训过，最终一段从 `model_7200.pt` 恢复，新增 26592 轮，
加上此前累计的 3408 轮，合计完成用户要求的 30000 轮。所以上面的从头模板用于理解
同一套配置，不代表历史实验从开始到结束的每一条命令。

历史第一阶段记录：
[stage1_20261106T093020Z.json](/workspace/RoboNaldo/logs/k1_training/stage1_20261106T093020Z.json)。
最终模型：
[model_33791.pt](/workspace/RoboNaldo/logs/rsl_rl/k1_flat/2026-11-06_09-30-30_k1_stage1_30000/model_33791.pt)。

| 有效设置 | 第一阶段 | 当前第二阶段 2a |
| --- | --- | --- |
| 预设 | `tracking_legs_params.yaml` | `task_legs_params_1.yaml` |
| `stage` | `tracking` | `task` |
| 真实球/触球传感器 | 不生成 | 生成 |
| `motion_weight` | 1.0 | 1.0 |
| `goal_weight` | 0.0 | 0.8 |
| `reg_weight` | 0.05 | 0.2 |
| `start_time_sampling_fraction` | 1.0 | 0.05 |
| 重置时 yaw 扰动范围 | ±0.1 rad | ±0.05 rad |
| 定时速度推扰 | 关闭 | 保留，间隔 1–3 秒 |
| `use_rough_terrain` | false | false |
| `jump_flag` / `adapt_motion_flag` | false / false | false / false |

第一阶段从整个参考动作范围采样起点，并通过失败统计加强难点学习；第二阶段将
起始采样限制到动作开头约 5% 的范围。`critical_frame_adaptive_sampling` 是额外的
关键帧机制开关，和 `_adaptive_sampling()` 中的失败统计采样需要分别阅读。

## 4. 最重要的 Python 文件，按这个顺序读

下列路径都在项目目录中，点击可打开对应源码。

| 顺序 | 文件 | 建议先理解的问题 |
| --- | --- | --- |
| 1 | [scripts/k1/launch_training.py](/workspace/RoboNaldo/scripts/k1/launch_training.py:29) | 参数如何变成后台训练命令？PID、日志和总轮数怎样记录？ |
| 2 | [scripts/rsl_rl/train.py](/workspace/RoboNaldo/scripts/rsl_rl/train.py:172) | 如何创建环境、恢复模型，再调用 `runner.learn()`？ |
| 3 | [config/k1/__init__.py](/workspace/RoboNaldo/source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/k1/__init__.py:5) | `--task` 名称如何对应环境类和算法配置？ |
| 4 | [config/k1/flat_env_cfg.py](/workspace/RoboNaldo/source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/k1/flat_env_cfg.py:42) | G1 通用环境怎样替换成 K1？身体名、奖励、球和传感器怎样调整？ |
| 5 | [robots/k1.py](/workspace/RoboNaldo/source/whole_body_tracking/whole_body_tracking/robots/k1.py:57) | USD、浮动基座、初始姿态、PD 增益、力矩和动作缩放如何定义？ |
| 6 | [tracking_env_cfg.py](/workspace/RoboNaldo/source/whole_body_tracking/whole_body_tracking/tasks/tracking/tracking_env_cfg.py:939) | 场景、观测、动作、奖励、重置、终止如何组合？ |
| 7 | [config/k1/agents/rsl_rl_ppo_cfg.py](/workspace/RoboNaldo/source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/k1/agents/rsl_rl_ppo_cfg.py:7) | K1 的 PPO 配置改了哪些默认值？ |
| 8 | [config/g1/agents/rsl_rl_ppo_cfg.py](/workspace/RoboNaldo/source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/g1/agents/rsl_rl_ppo_cfg.py:6) | K1 继承的网络结构、学习率和 PPO 超参数在哪里？ |
| 9 | [task_params.py](/workspace/RoboNaldo/source/whole_body_tracking/whole_body_tracking/tasks/tracking/task_params.py:170) | YAML 路径、继承、字段校验和展开快照如何实现？ |
| 10 | [task_overrides.py](/workspace/RoboNaldo/source/whole_body_tracking/whole_body_tracking/tasks/tracking/task_overrides.py:46) | `weight`、`weight_scale` 和终止阈值怎样写入环境？ |

任务注册的实际关系是：

```text
Tracking-Body-Frame-Flat-K1-v0
  环境类：K1FlatBodyFrameEnvCfg
    继承 TrackingWorldPosEnvCfg → TrackingEnvCfg
  算法类：K1FlatPPORunnerCfg
    继承 G1FlatPPORunnerCfg
```

K1 复用通用算法和任务结构，机器人本体由 `robots/k1.py` 替换。这里出现 G1 父类，
表示复用了配置和代码；实际任务和本体仍以 K1 子类及运行时配置为准。

环境主文件里的几个入口值得逐个查：

| 类或函数 | 内容 |
| --- | --- |
| `MySceneCfg` | 地面、机器人占位、球、灯光、接触传感器 |
| `CommandsCfg` / `MotionCommandCfg` | 参考动作、关键帧、重置采样与球任务状态 |
| `ActionsCfg` | 将网络输出变成关节位置目标 |
| `ObservationsBodyFrameCfg` | Actor 与 Critic 各自获得的输入 |
| `RewardsCfg` / `K1RewardsCfg` | 通用奖励及 K1 专项奖励 |
| `EventCfg` | 摩擦、关节默认位置、质心随机化和推扰 |
| `TerminationsCfg` | 回合超时、非有限值及跟踪失败条件 |
| `apply_tracking_task_params()` | 将所选 YAML 写入环境配置 |
| `TrackingEnvCfg.__post_init__()` | 仿真步长、控制间隔等基础初始化 |

## 5. YAML 文件与继承链

公共 YAML 根目录：

```text
/workspace/RoboNaldo/source/whole_body_tracking/whole_body_tracking/tasks/tracking/yaml/
```

第一阶段：

```text
k1_right_kick/tracking_legs_params.yaml       K1 腿部/脚部跟踪与平滑奖励
  inherits: k1_right_kick/tracking_params.yaml
    inherits: right_kick/tracking_params.yaml
```

第二阶段：

```text
k1_right_kick/task_legs_params_1.yaml         当前实际选择的预设
  inherits: k1_right_kick/task_params_1.yaml  K1 的球位置、范围、右脚名称
    inherits: right_kick/task_params_1.yaml  通用 Stage 2a 设置
```

可直接打开：

- [tracking_legs_params.yaml](/workspace/RoboNaldo/source/whole_body_tracking/whole_body_tracking/tasks/tracking/yaml/k1_right_kick/tracking_legs_params.yaml)
- [tracking_params.yaml](/workspace/RoboNaldo/source/whole_body_tracking/whole_body_tracking/tasks/tracking/yaml/k1_right_kick/tracking_params.yaml)
- [task_legs_params_1.yaml](/workspace/RoboNaldo/source/whole_body_tracking/whole_body_tracking/tasks/tracking/yaml/k1_right_kick/task_legs_params_1.yaml)
- [task_params_1.yaml](/workspace/RoboNaldo/source/whole_body_tracking/whole_body_tracking/tasks/tracking/yaml/k1_right_kick/task_params_1.yaml)
- [通用 tracking_params.yaml](/workspace/RoboNaldo/source/whole_body_tracking/whole_body_tracking/tasks/tracking/yaml/right_kick/tracking_params.yaml)
- [通用 task_params_1.yaml](/workspace/RoboNaldo/source/whole_body_tracking/whole_body_tracking/tasks/tracking/yaml/right_kick/task_params_1.yaml)

当前继承实现使用 `inherited_params.update(params)`，是顶层覆盖。子文件如果定义
`reward_overrides`，父文件的这整个键会被替换，不会逐项递归合并。
因此，判断最终奖励权重应结合 Python 定义和本次运行的 `params/env.yaml`。

`weight` 和 `weight_scale` 的含义也不同：

```yaml
reward_overrides:
  motion:
    motion_leg_joint_pos:
      weight: 2.0         # 直接把最终权重设成 2.0
      params:
        std: 0.35         # 该项指数跟踪奖励的误差尺度
```

若某项写 `weight_scale: 2.0`，应用器会设置为 `2.0 × 对应类别权重`。
它不会再乘一次该奖励项原来的 Python 权重。同一项不能同时写 `weight` 和 `weight_scale`。

当前两阶段共同保留的专项设置：

| 参数 | 有效值 | 学习含义 |
| --- | --- | --- |
| `motion_global_anchor_pos.weight` | 1.0 | 跟踪躯干锚点的位置 |
| `motion_global_anchor_ori.weight` | 0.5 | 跟踪躯干锚点的姿态 |
| `motion_body_pos.params.std` | 0.2 m | 身体位置跟踪误差尺度 |
| `motion_leg_joint_pos.weight` | 2.0 | 加强左右髋俯仰、膝俯仰共 4 个关节的参考跟踪 |
| `motion_leg_joint_pos.params.std` | 0.35 rad | 上述关节角误差尺度 |
| `motion_feet_pos.weight` | 2.0 | 加强双脚参考位置跟踪 |
| `motion_feet_pos.params.std` | 0.1 m | 双脚位置误差尺度 |
| `action_rate_l2.weight` | 0.0 | 关闭这一项原始动作差分惩罚 |
| `joint_target_rate_l2.weight` | -0.5 | 按缩放后的物理角度变化惩罚抖动 |
| `arm_default_pose.weight` | 0.0 | 关闭把手臂拉回默认姿势的这一项奖励 |

`std` 越小，同样误差下的指数奖励一般下降得越快；它控制跟踪容忍程度，和 PPO 的探索噪声
`init_noise_std` 是不同参数。关闭 `arm_default_pose` 后，手臂仍受参考动作跟踪、动力学和其他奖励影响。

当前第二阶段的球相关有效设置：

```yaml
stage: task
motion_weight: 1.0
goal_weight: 0.8
reg_weight: 0.2
main_foot_name: right_foot_link
ball_init_state_pos: [0.17, 0.70, 0.12]
ball_init_state_vel: [0.0, 0.0, 0.0]
static_ball_probability: 1.0
init_pos_range: 0.03
init_vel_range: 0.0
init_yaw_range: 0.05
start_time_sampling_fraction: 0.05
use_rough_terrain: false
adapt_motion_flag: false
jump_flag: false
use_ontime_ball_reset: false
rigid_num: 18
```

`init_pos_range` 是球 XY 初始随机范围的半宽，即 ±0.03 m。静止球表示球初速度为零，
球依然是可以被踢走的刚体。球半径 0.115 m、质量 0.41 kg，定义在 `MySceneCfg`。
`rigid_num` 用于 GPU 接触 patch 缓冲容量 `10 × 2^rigid_num`，与机器人关节数量分开。

第一阶段虽然继承文件中也有球参数，K1 的 `configure_robot()` 会根据 `stage: tracking`
把球与球传感器移出场景，并为相关观测提供零值占位，以保持网络输入结构兼容。

## 6. 动作文件和机器人本体

当前 NPZ 是已按 Isaac 中 K1 名称和顺序整理的文件：

| 数组 | 实际形状 | 含义 |
| --- | --- | --- |
| `fps` | `(1,)`，值 50 | 参考动作采样频率 |
| `joint_pos` | `(612, 22)` | 各帧关节角，rad |
| `joint_vel` | `(612, 22)` | 各帧关节角速度，rad/s |
| `body_pos_w` | `(612, 23, 3)` | 刚体世界坐标位置，m |
| `body_quat_w` | `(612, 23, 4)` | 刚体姿态四元数 |
| `body_lin_vel_w` | `(612, 23, 3)` | 刚体世界坐标线速度 |
| `body_ang_vel_w` | `(612, 23, 3)` | 刚体世界坐标角速度 |
| `joint_names` | `(22,)` | 必须与 Isaac 机器人关节顺序一致 |
| `body_names` | `(23,)` | 必须与 Isaac 机器人刚体顺序一致 |

参考动作共 612 帧，按 50 Hz 对应 12.24 秒的播放步数。文件中的实际关节顺序由 Isaac
解析机器人得到，不能只看手臂/腿分组或按字母排序。`MotionLoader` 会检查有名动作的顺序和数量。

相关代码：

- [motion_defaults.py](/workspace/RoboNaldo/scripts/k1/motion_defaults.py)：训练辅助脚本共享的默认动作路径。
- [motion_loader.py](/workspace/RoboNaldo/source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/motion_loader.py:24)：读取并检查数组。
- [commands.py](/workspace/RoboNaldo/source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/commands.py:784)：参考时间、重置采样与球任务状态。
- [retarget_g1_motion.py](/workspace/RoboNaldo/scripts/k1/retarget_g1_motion.py)：从 G1 参考做 K1 逆运动学重定向的工具。
- [prepare_motion.py](/workspace/RoboNaldo/scripts/k1/prepare_motion.py)：整理 Isaac 顺序并检查参考和 PD rollout 的工具。

训练直接读取 `--motion_file` 指向的 NPZ。学习当前训练时，不需要重新转换或覆盖这个动作。

机器人资源实际位置：

```text
source/whole_body_tracking/whole_body_tracking/assets/booster_k1/
├── K1_22dof.urdf
└── usd/K1_22dof.usd
```

`assets.py` 中的 `ASSET_DIR` 指向包内 `whole_body_tracking/assets/`。机器人资源位置应以
`robots/k1.py` 读取的路径为准。

`robots/k1.py` 通过 `ImplicitActuatorCfg` 设置各关节刚度、阻尼、armature、力矩及速度上限。
当前是浮动基座、重力开启的 Isaac 隐式 PD 基线；电机延迟和完整力矩随转速变化模型尚未实现。

## 7. 网络输出如何让 K1 运动

当前 Actor 输入 428 维，Critic 输入 569 维，Actor 输出 22 维动作。身体坐标系任务使用
`ObservationsBodyFrameCfg`，里面包含参考命令、锚点信息、关节状态及历史动作等；Critic
还使用更多身体状态信息。这些维度来自当前任务日志，并非任意机器人都固定相同。

大致的数据流：

```text
参考 NPZ + 当前机器人物理状态 → 观测 → 策略网络 → 22 维动作
  → 缩放与偏置 → 关节位置目标 → Isaac 隐式 PD 与物理积分
  → 新状态、奖励、终止信号 → PPO 更新
```

本地 Isaac Lab `JointPositionAction` 的实际处理顺序为：

```text
q_target = clamp(q_default + scale * action, joint_lower_limit, joint_upper_limit)
```

其中 `q_default` 来自机器人的默认关节姿态，`scale` 来自 `K1_ACTION_SCALE`，
K1 配置用 URDF 上下限设置目标限幅。网络输出经过处理后作为关节位置目标提交给仿真。
这里依据实际动作类实现说明，通用配置中关于 raw action clipping 的旧注释不适用于这一处理顺序。

隐式 PD 的概念近似为 `tau = Kp * (q_target - q) - Kd * q_dot`，实际约束由物理求解器处理。
网络能够依据实时状态修正目标，因此参考动作跟踪与直接逐帧写入机器人姿态有不同用途。

仿真与控制频率：

```text
物理时间步 dt = 0.005 秒       → 200 Hz
控制间隔 decimation = 4       → 每 4 个物理步更新一次动作
策略控制步长 = 0.02 秒        → 50 Hz
每回合时长上限 = 15 秒
```

跟踪奖励实现见 [rewards.py](/workspace/RoboNaldo/source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/rewards.py:250)。
例如腿关节奖励使用 `exp(-mean((q_ref-q)^2)/std^2)`，再由奖励管理器应用权重和时间步。

终止条件见 [terminations.py](/workspace/RoboNaldo/source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/terminations.py:42)。
当前 `anchor_pos` 与 `ee_body_pos` 检查的是高度方向的参考误差，不能把 YAML 的阈值解释为
所有三维方向的距离阈值。第一阶段躯干阈值 0.2 m，双脚 0.2 m、双手 0.25 m；
当前第二阶段躯干阈值 0.5 m，双脚和双手均为 0.35 m。

## 8. PPO 参数与“一轮训练”

K1 算法配置只改了实验名、保存频率和新建策略的初始噪声；多数参数继承 G1 父类：

| 参数 | 当前配置值 | 用途 |
| --- | --- | --- |
| `num_steps_per_env` | 20 | 每次 PPO 迭代每个环境采集的控制步数 |
| Actor 隐藏层 | `[512, 256, 128]` | 决定动作的网络 |
| Critic 隐藏层 | `[512, 256, 128]` | 估计价值的网络 |
| `activation` | `elu` | 网络激活函数 |
| `learning_rate` | `5e-5` | 配置中的初始学习率 |
| `schedule` | `adaptive` | 根据 KL 等逻辑调整学习率 |
| `num_learning_epochs` | 5 | 同一批 rollout 数据训练的轮数 |
| `num_mini_batches` | 4 | 每个学习 epoch 划分的小批次数 |
| `clip_param` | 0.2 | PPO 策略比值裁剪尺度 |
| `gamma` | 0.99 | 折扣因子 |
| `lam` | 0.95 | GAE 参数 |
| `entropy_coef` | 0.002 | 探索相关项系数 |
| `desired_kl` | 0.01 | 自适应学习率的目标 KL 尺度 |
| `max_grad_norm` | 1.0 | 梯度范数裁剪 |
| `save_interval` | 100 | 每约 100 次迭代保存检查点，结束时也保存 |
| `policy.init_noise_std` | 0.3 | 新建策略的初始原始动作噪声设置 |

一次训练迭代大致采集 `1024 × 20 = 20480` 条状态转移，再进行
`5 × 4 = 20` 次小批量优化。一个 rollout 覆盖每个环境约 0.4 秒的仿真时间。
所以 30000 次 PPO 迭代和把完整动作重复播放 30000 遍是两个计数。

恢复训练会读入检查点中的优化器和已学噪声。当前第二阶段没有传 `--noise_std` 或
`--noise_std_rad`，因此不能把 `init_noise_std: 0.3` 解释为恢复后所有时刻的固定噪声值。
学习率也可能在训练中调整；应结合运行日志或检查点看实际状态。

当前本地 RSL-RL 恢复后的迭代标签规则：

```text
起始标签 33791
本次新增迭代 30000
最后标签 33791 + 30000 - 1 = 63790
```

因此预计最终保存文件叫 `model_63790.pt`。网页的 `本次训练轮数` 单独统计本阶段新增更新，
显示 0–30000；检查点文件名中的数字表示训练器迭代标签。

## 9. 真正复现一次运行，要看保存下来的配置

当前第二阶段输出目录：

```text
/workspace/RoboNaldo/logs/rsl_rl/k1_flat/
  2026-11-09_01-49-46_k1_stage2a_static_ball_30000/
    model_*.pt
    params/
      env.yaml
      agent.yaml
      task_params.yaml
    events.out.tfevents.*
```

| 文件 | 学习和复现用途 |
| --- | --- |
| [params/task_params.yaml](/workspace/RoboNaldo/logs/rsl_rl/k1_flat/2026-11-09_01-49-46_k1_stage2a_static_ball_30000/params/task_params.yaml) | 已展开继承的任务 YAML，不再依赖父文件的后续修改 |
| [params/env.yaml](/workspace/RoboNaldo/logs/rsl_rl/k1_flat/2026-11-09_01-49-46_k1_stage2a_static_ball_30000/params/env.yaml) | Python、任务 YAML 与命令行组合后保存的环境配置，查看实际奖励、本体和终止设置 |
| [params/agent.yaml](/workspace/RoboNaldo/logs/rsl_rl/k1_flat/2026-11-09_01-49-46_k1_stage2a_static_ball_30000/params/agent.yaml) | 本次算法、网络、保存频率等设置 |
| `model_*.pt` | 模型、优化器和迭代等检查点状态 |
| [logs/k1_training/current_run.json](/workspace/RoboNaldo/logs/k1_training/current_run.json) | 当前任务命令、PID、日志、来源模型和目标轮数 |
| [logs/k1_training/status.json](/workspace/RoboNaldo/logs/k1_training/status.json) | 监控器更新的进度与评估结果 |

第一阶段对应的快照目录是：
`logs/rsl_rl/k1_flat/2026-11-06_09-30-30_k1_stage1_30000/params/`。

例如，当前第二阶段 `env.yaml` 中 `error_ball_to_target.weight` 为 16.0，
`robot_ball_contact.weight` 为 4.0，`ball_velocity.weight` 约 0.32。
它们来自当前 Python 基础定义与类别权重；子 YAML 替换了父文件的 `reward_overrides`，
所以应从最终环境快照核对，而不是把父 YAML 里的所有奖励覆盖项逐项叠加。

修改磁盘上的 YAML 不会自动改变已经创建的训练环境。以后做实验时，应另建预设、
明确起始检查点和实验名，再启动新任务并对照其快照。

## 10. 查看、评估与修改的学习顺序

先打开第二阶段的 `task_legs_params_1.yaml`，沿 `inherits` 读两层父文件，再同时打开
本次 `params/task_params.yaml` 与 `params/env.yaml`，找出一个字段如何变成最终设置。

接着读 `flat_env_cfg.py → robots/k1.py`，定位 K1 的身体名、关节目标、增益与球开关。
然后读 `tracking_env_cfg.py` 的观测、动作、奖励、终止配置，追到 `mdp/` 里的函数实现。
最后读 `rsl_rl_ppo_cfg.py → train.py → MotionOnPolicyRunner → 本地 RSL-RL OnPolicyRunner`，
理解采样、优势估计、PPO 更新与检查点恢复。

| 想研究什么 | 先看或修改哪里 |
| --- | --- |
| 改参考动作 | 命令的 `--motion_file`，先检查 K1 名称、顺序、维度和采样频率 |
| 改球初始位置和范围 | `k1_right_kick/task_params_1.yaml` 的相关字段 |
| 改现有奖励权重与 std | 选择新的任务 YAML，通过 `reward_overrides` 配置 |
| 加新奖励函数 | `mdp/rewards.py`，再在环境奖励配置中注册 |
| 改回合失败条件 | YAML `termination_overrides` 与 `mdp/terminations.py` |
| 改机器人增益、动作尺度或资源 | `robots/k1.py` 以及 `config/k1/flat_env_cfg.py` |
| 改网络和 PPO 超参数 | K1 的 `agents/rsl_rl_ppo_cfg.py`，同时检查继承的父类 |
| 改输入信息 | `ObservationsBodyFrameCfg` 与 `mdp/observations.py`；输入维度变化会影响旧模型兼容性 |
| 改网页 | `scripts/k1/viewer.html`、`viewer_server.py` 与 `viewer.py` |

评估代码是 [evaluate_tracking.py](/workspace/RoboNaldo/scripts/k1/evaluate_tracking.py)。
无摄像头的第一阶段固定起点评估示例：

```bash
python scripts/k1/evaluate_tracking.py \
  --checkpoint /workspace/RoboNaldo/logs/rsl_rl/k1_flat/2026-11-06_09-30-30_k1_stage1_30000/model_33791.pt \
  --motion /workspace/RoboNaldo/motions/k1_right_kick_natural_arm_swing_v3.npz \
  --yaml /workspace/RoboNaldo/logs/rsl_rl/k1_flat/2026-11-06_09-30-30_k1_stage1_30000/params/task_params.yaml \
  --num_envs 8 --steps 650 --start_frames 0,230,250,270 \
  --output /tmp/k1_stage1_learning_eval.json \
  --headless --device cuda:1 \
  --kit_args="--/renderer/multiGpu/enabled=false"
```

默认评估关闭部分训练随机化，网页观看也采用便于观察的设置。要测试保留训练扰动的表现，
评估时显式加 `--with_dr`。判断第二阶段效果还需看注册触球、传感器实测接触、球速和目标命中，
并记录评估的起点、随机种子和随机化选项。

当前周期评估由 [watch_training.py](/workspace/RoboNaldo/scripts/k1/watch_training.py) 负责，
按约 1000 次更新触发独立评估；训练器的保存频率则为 100 次。
网页由独立的 [viewer.py](/workspace/RoboNaldo/scripts/k1/viewer.py) 载入已保存模型实时推理，
训练轮数从日志和监控记录读取。顶部阶段按钮选择观看实例，参考动作按钮播放目标动作文件。

最后可用以下只读命令学习当前启动记录和配置，不会启动训练：

```bash
cd /workspace/RoboNaldo
python -m json.tool logs/k1_training/current_run.json
cat source/whole_body_tracking/whole_body_tracking/tasks/tracking/yaml/k1_right_kick/task_legs_params_1.yaml
cat logs/rsl_rl/k1_flat/2026-11-09_01-49-46_k1_stage2a_static_ball_30000/params/agent.yaml
```
