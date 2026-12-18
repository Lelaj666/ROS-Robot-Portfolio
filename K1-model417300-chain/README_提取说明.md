# model_417300.pt 专用训练链条提取包

本包以最终已部署的 `model_417300.pt` 为终点，沿启动记录的 `resume_run`、`resume_checkpoint`、原始训练日志和已记录的 SHA256 反向追溯。原工作区文件未被删除或修改。

## 保留内容

- 实际继承链共 37 段训练；每段仅保留传给下一段的衔接模型，最后一段保留 `model_417300.pt`。阶段包括动作跟踪（本说明归为 1a）、2a、2b，以及原标签为 3 和 3a 的后续适应训练。
- 原始启动记录、有效参数快照、相应 YAML 及其继承配置、历史源码 diff 和已有源码快照。
- 训练文本日志和 TensorBoard 曲线：截止到该段被后续采用的检查点，未继续保留其后的训练片段。事件文件保留原始 TFRecord 字节前缀。
- 所保留训练过程的评估 JSON，以及阶段衔接模型已有的诊断数据。
- `right_kick.npz` 源数据、G1→K1 重定向结果、自然站立修正、平滑、自然摆臂 v3 中间结果和实际训练 NPZ；目录清单只保留这一段右脚踢球。
- K1 训练及动作处理所需代码、机器人模型、网格、共用模块及许可证。
- 最终 MotionLab 注册、物理状态录制、评估与部署验证文件，以及对应的服务端和浏览器资源。
- 环境版本清单和安装约束。未再次打包几十 GB 的 Python/Isaac 二进制运行环境；已有完整备份可配合使用。

## 实际来源与边界

1. 实际链条有多次续训，以及 2b 后返回 2a 调整力量的过程，不能简化成四个彼此独立的训练目录。详见 `训练链条.md`、`training_chain.csv` 和 `training_chain.json`。
2. 后来另开的“论文版 1a”、左脚训练、多技能蒸馏、未被继承的训练分支、其它动作数据、自动保存的非衔接模型、最后阶段 417300 之后的训练权重均未纳入。
3. 当前能以哈希核实的数据起点是 `datasets/Motion Dataset/Unitree G1/right_kick.npz`。原参考说明记载其来自 GVHMR + GMR，但工作区现有证据未确认对应的原始人体视频和人体重建文件。因此本包没有将本地 PromptHMR 视频工程冒充为这一动作的来源，也没有纳入无关视频。它是从已证实的数据起点到部署的提取包。
4. 最早两段未找到原始启动 JSON；其继承关系由原始训练日志中的模型加载路径、从第 0 轮开始的记录、参数快照及模型文件确认。没有伪造原始启动记录。
5. 新近训练记录有来源检查点哈希时已核对；早期没有哈希记录的边使用原始加载路径确认。核验数量见 `extraction_validation.json`。
6. 保存的当前源码与历史源码快照分别保留。未宣称当前源码逐字等同于每个历史时点，亦未重新训练或承诺随机训练可逐位复现模型。
7. 少量通用模块同时含有其他机器人或功能的定义；这些模块是当前代码导入所需，保留原样，未通过删改源码制造一个未经验证的新分支。

## 目录与使用

```text
K1_model417300_chain/
├── README_提取说明.md
├── 训练链条.md
├── training_chain.csv / training_chain.json
├── file_manifest.json                 每个提取文件的来源、用途和哈希
├── extraction_validation.json         继承关系与来源核验结果
├── dependencies/                      外部运行环境和源码版本说明
└── workspace/                         保留原工作区相对目录
    ├── datasets/                      仅 right_kick 数据起点
    ├── RoboNaldo/                     对应训练链、代码及部署记录
    ├── supermimic_vibed/               单动作处理数据和 MotionLab
    ├── IFI_BOOSTER_MIMIC/              导入所需函数及 K1 模型
    └── video2robot/                    仅实际使用的 GMR G1 模型资产
```

建议先查看训练链条表，再查看对应 run 的 `params/`、启动 JSON 和保留模型。原始启动参数中的训练预算可能大于最后被采用的检查点；本包以表中所列的衔接检查点为准。

解压到单独目录查看。迁移运行时先配置兼容的 Linux/NVIDIA/Isaac 环境，再将 `workspace/` 内容映射到目标工作区，并调整保存的 `/workspace/...` 路径。不要直接覆盖正在使用的完整工作区：本包中的动作清单和部分日志是有意筛选的版本。

部署检查点位于：

`workspace/RoboNaldo/logs/rsl_rl/k1_flat/2026-12-11_01-23-20_k1_stage3a_arm_action_penalty_10000/model_417300.pt`

使用已有兼容环境进行独立评估的示例（按实际解压位置调整路径）：

```bash
cd /workspace/RoboNaldo
python scripts/k1/evaluate_tracking.py \
  --checkpoint logs/rsl_rl/k1_flat/2026-12-11_01-23-20_k1_stage3a_arm_action_penalty_10000/model_417300.pt \
  --motion motions/k1_right_kick_natural_arm_swing_v3.npz \
  --yaml logs/rsl_rl/k1_flat/2026-12-11_01-23-20_k1_stage3a_arm_action_penalty_10000/params/task_params.yaml \
  --num_envs 64 --steps 650 --start_frames 0 \
  --output outputs/model417300_recheck.json --headless --device cuda:0
```

MotionLab 的默认任务应明确指定为：

`robonaldo_k1_right_kick_417300_deploy_20261216`

原始数据处理工具保留原样；目录清单已筛选为单动作。重新处理时应从本包保存的单动作输入开始，避免让历史批处理脚本扫描其它完整动作库。
