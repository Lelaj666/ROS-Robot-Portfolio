# K1 右脚踢球网络在 MotionLab 的部署验证

使用筛选记录中的已选网络 `model_417300.pt`。12 月 15 日自然摆臂续训未通过筛选，未替换已选网络。

MotionLab 服务：`http://127.0.0.1:8765/`。在远程 VS Code 中按 F1，选择「MotionLab: 打开完整界面」，任务选择「K1 · 右脚踢球网络 417300 · 足球场部署验证」，选择右脚踢球动作和足球训练场。

直接路由：
`/?run=robonaldo_k1_right_kick_417300_deploy_20261216&clip=k1_right_kick&checkpoint=ckpt_417300.pt&scene=football&view=iso&autoplay=1`

适配器在 RoboNaldo 的 Isaac Lab / PhysX 环境加载网络，执行观测到动作的推理，导出真实物理状态供 MotionLab 三维回放。网络未转换成浏览器内模型。保留训练时足球、球门与动力学配置；球场背景线属于显示层。页面球位与障碍配置在此任务中禁用。世界坐标整体绕 Z 轴旋转 -90 度，使训练环境的 +Y 朝向对应页面 +X，关节角不变。

64 环境，seed 123，从动作第 0 帧开始，每环境 650 步。完整动作完成率 100%，任务定义的目标命中率 75%，启发式注册触球率 85.9375%，接触力历史检测到足部触球的比例 100%。接触力当前采样检测率为 26.5625%，不能与包含物理子步的历史检测混用。数据见 evaluation.json。

浏览器验证：612 帧，50 Hz，22 个关节，足球和机器人轨迹长度一致，WebGL 画面加载正常，无页面脚本错误。截图 motionlab_football.png，检查结果 browser_validation.json。

平台支持通过运行模型仿真接口再次执行此检查点。初次录制以 64 环境进行评估；平台再次录制使用单环境，随机采样轨迹可能不同，不能将单次表现当作上述批量成功率。

接口适配代码：`RoboNaldo/scripts/k1/motionlab_export.py`、`evaluate_tracking.py`、`publish_motionlab.py` 和 `supermimic_vibed/dashboard/server.py`。

重新注册已选网络（在 dashboard Python 环境执行）：
`/workspace/supermimic_vibed/.runtime/isaaclab3/bin/python /workspace/RoboNaldo/scripts/k1/publish_motionlab.py`

此命令将原始 64 环境录制中的 env 0 回放重新发布。验收结果仅覆盖原训练任务配置、固定随机种子；未测试新增障碍任务或实机。
