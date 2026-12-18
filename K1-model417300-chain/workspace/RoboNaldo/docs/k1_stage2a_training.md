# K1 第二阶段 2a：小范围静止球训练

从已完成的第一阶段 `2026-11-06_09-30-30_k1_stage1_30000/model_33791.pt`
恢复模型和优化器。本阶段新增 30000 次 PPO 更新，计数从 0 开始；第一阶段的
30000 次保留为历史，不计入本阶段进度。预期最终文件标签为 `model_63790.pt`。

预设为 `k1_right_kick/task_legs_params_1.yaml`，继承项目的 Stage 2a 任务配置，
保留 K1 腿关节、双脚位置和物理角度动作平滑奖励，关闭手臂默认姿态正则，继续
跟踪用户优化的自然摆臂动作。机器人控制参数、力矩和关节限位沿用第一阶段。

- 参考：`motions/k1_right_kick_natural_arm_swing_v3.npz`，612 帧、50 Hz。
- 真实足球恢复；中心初始位置 `[0.17, 0.70, 0.12]` m。
- 球的 XY 随机范围为 ±0.03 m，初始线速度为 0，静止球概率为 1。
- `goal_weight=0.8`；启用触球、球速、目标距离和射门奖励，运动跟踪继续保留。
- 不启用动态来球、跳跃触发、混合地形或运动自适应；任务阶段的既有随机化保留。
- 使用 1024 个并行环境，每 100 次保存；每约 1000 次做独立评估。

新评估同时报告注册触球率、右脚与球传感器实测接触率、水平峰值球速及目标命中率。
注册触球沿用项目的速度变化/近脚窗口判断；实测接触另由球到右脚的接触力矩阵确认。
目标命中沿用项目的注册射门距离目标小于 0.5 m 的判定，不以动作完成代替射门成功。

环境预检 `logs/k1_validation/stage2a_env_preflight.json`：4 环境、24 步，22 维动作，
球刚体/传感器存在、脚部奖励仅选择双脚，观测和奖励有限。17 项单元测试通过，
其中新增第二阶段从来源检查点单独计数的测试。

训练前基线 `logs/k1_validation/stage2a_before_training.json`：第一阶段最终模型，
8 次固定起点测试，起始帧为 0、230、250、270，各 2 次。两次从头开始均完成
12.24 秒动作；注册触球 4/8，传感器实测右脚触球 3/8，目标命中 0/8。
这是关闭随机扰动的一组固定起点测试，不代表随机扰动下的成功率。

启动记录 `logs/k1_training/stage2a_handoff.json`；实时状态仍为
`logs/k1_training/current_run.json` 和 `logs/k1_training/status.json`。
第一阶段的最终记录和状态归档在 `logs/k1_training/stage2a_artifacts/`，其中也保存
本阶段源码快照和 SHA256 清单。浏览器服务切换到带球场景，显示本阶段新增轮数。

```bash
conda activate robonaldo
source /workspace/robonaldo-env.sh
cd /workspace/RoboNaldo
python scripts/k1/launch_training.py \
  --yaml k1_right_kick/task_legs_params_1.yaml --curriculum_stage 2a \
  --num_envs 1024 --max_iterations 30000 --total_update_target 30000 \
  --run_name k1_stage2a_static_ball_30000 \
  --load_run 2026-11-06_09-30-30_k1_stage1_30000 --checkpoint model_33791.pt
```

上面的命令是启动配置记录；已有记录中的训练在运行时，启动器会拒绝重复启动。
本阶段结束后依据触球与命中评估决定是否进入更大范围静止球训练，不自动跳到动态来球。

## 在同一个页面切换观看阶段

浏览器入口仍是服务器的 `8766`。页面顶部提供第一阶段、第二阶段和参考动作三个按钮，
切换后画面、训练进度、模型名称及播放控制对应所选阶段。第一阶段使用已完成的
`model_33791.pt` 在无球场景中实时推理，显示历史训练的 30000 轮；第二阶段使用带球
场景并显示当前训练轮数。参考动作按钮播放重定向动作视频。

两个观看实例独立运行：第二阶段在 `8766`，第一阶段在 `8767`。主入口通过
`/views/stage1/` 转发第一阶段画面和控制，浏览器只需转发 `8766`。观看切换会保留各自
的播放状态，后台第二阶段训练继续运行，无客户端时观看实例自动空闲。

页面代码是 `scripts/k1/viewer.html`，阶段入口配置是 `scripts/k1/viewer_views.json`。
主观看实例增加 `--views_config scripts/k1/viewer_views.json`；第一阶段实例使用
`--port 8767 --training_record logs/k1_training/stage1_20261106T093020Z.json`，并指定第一阶段
检查点和该训练目录内的 `params/task_params.yaml`。完整启动参数分别保存在
`logs/k1_viewer/launch.json` 和 `logs/k1_viewer/stage1_live_launch.json`。

验证：23 项单元测试通过；真实 Chromium 浏览器检查通过第一阶段与第二阶段来回切换、
对应阶段的暂停/继续、参考视频播放、快速切换时丢弃旧响应，以及手机宽度布局。
结果保存在 `logs/k1_viewer/stage_switch_browser_validation.json`，相关截图同目录。
