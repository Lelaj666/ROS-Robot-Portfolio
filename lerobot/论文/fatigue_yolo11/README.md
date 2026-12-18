# YOLO11n 可见光疲劳特征检测

数据集：`/workspace/Fatigue_VisibleLight.v3-aug.yolov11`。
类别沿用原始数据：`closed_eye`、`closed_mouth`、`open_eye`、`open_mouth`。
该模型检测眼睛、嘴巴的状态；不直接输出疲劳判定。

## 数据检查

```bash
cd /workspace/fatigue_yolo11
/workspace/envs/yolo11-fatigue/bin/python train.py --audit-only
```

检查报告写入 `dataset_audit.json`。缺失标注、无效标注、损坏图像、空训练集或空验证集会阻止启动训练。空标注按背景图处理，需要确认是否符合真实内容。不会修改原始标注或重新划分数据。

`data.local.yaml` 使用绝对数据根目录，修正导出文件中的相对路径问题。

## 训练

```bash
cd /workspace/fatigue_yolo11
/workspace/envs/yolo11-fatigue/bin/python -u train.py \
  --device 2 --epochs 100 --imgsz 640 --batch 32 --workers 0
```

使用 COCO 预训练 `yolo11n.pt` 微调，随机种子 42，验证指标连续 20 轮无提升时提前停止。GPU 编号以启动时的可用资源为准。

当前容器 `/dev/shm` 只有 64 MiB，因此默认使用 `workers=0`。即使传入 `--workers 8`，检测到可用共享内存低于 256 MiB 时也会自动改为 0，避免数据加载进程因 Bus error 退出。

后台运行并保存日志：

```bash
cd /workspace/fatigue_yolo11
nohup /workspace/envs/yolo11-fatigue/bin/python -u train.py \
  --device 2 --epochs 100 --imgsz 640 --batch 32 --workers 0 \
  > train.log 2>&1 &
```

输出保存在 `runs/yolo11n_fatigue/`（已有同名实验时自动递增）：

- `weights/best.pt`：最佳验证指标对应的权重。
- `weights/last.pt`：最后一轮权重，可用于恢复训练。
- `results.csv`、`results.png`：训练和验证指标。
- `test/`、`summary.json`：训练完成后独立测试集评估结果。

恢复已中断的训练：

```bash
/workspace/envs/yolo11-fatigue/bin/yolo detect train \
  model=/workspace/fatigue_yolo11/runs/yolo11n_fatigue/weights/last.pt \
  resume=True device=2
```

训练方法参考：[Ultralytics YOLO11 官方文档](https://docs.ultralytics.com/models/yolo11/)。

## 毕设第二阶段：第一步，图片与视频检测

原始最佳模型为 `runs/yolo11n_fatigue/weights/best.pt`，推理入口只读取它。
固定 SHA-256：`c3c27d46cb3f4c0d4ca8858aa1d6a7f023d47d4da2e8b03614ce50054eed44f3`。

图片与本地视频共用 `predict_media.py`：

```bash
cd /workspace/fatigue_yolo11
/workspace/envs/yolo11-fatigue/bin/python -u predict_media.py \
  --source /完整路径/输入视频.mp4 --device auto
```

`--source` 也支持单张 JPG/PNG 图片。`--max-frames 300` 可只处理前 300 帧；默认 0 表示完整处理。
置信度、NMS IoU、输入分辨率、设备等参数集中在 `configs/inference.yaml`，默认置信度 0.50。
当前仅实现四类检测；未实现疲劳时序规则、报警、摄像头或 PyQt5。

每次推理生成唯一目录 `runs/predictions/输入文件名_时间_运行ID/`：

- `annotated.mp4` 或 `annotated.jpg`：检测框、类别、置信度及时间/FPS。MP4 使用 H.264，保留原视频播放帧率，额外添加 64 像素底栏；原文件不修改。
- `preview.jpg`、`frame_*.jpg`：按时间均匀抽取的效果截图。
- `detections.jsonl`：每帧的序号、源视频时间戳、四类检测框、置信度及耗时；无检测时为 `UNKNOWN`，不计作闭眼。
- `config.yaml`、`manifest.json`：实际配置、输入/模型/脚本哈希、运行版本、设备、来源备注、运行起止和状态。
- `summary.json`：逐类框数、无检测帧数、预测 FPS、完整处理 FPS、输出视频的完整解码验证结果。

预测 FPS 包含 YOLO 预处理、前向、后处理和框导出；首次调用的初始化开销也计入。
完整处理 FPS 另外包含视频解码、画框、写日志和编码，不等于仅模型前向 FPS。
逐帧记录优先使用源视频时间戳，缺失或非递增时记录显式的帧率推算时间戳；可视化输出采用源视频平均帧率的恒定帧率且无音轨，原始音视频保留。
此阶段没有报警或疲劳/打哈欠判断，`open_mouth` 和 `closed_mouth` 都只表示单帧检测类别。

检查一次实际运行的模型哈希、检测框、日志和视频：

```bash
/workspace/envs/yolo11-fatigue/bin/python tests/verify_media_run.py \
  --run-dir /workspace/fatigue_yolo11/runs/predictions/某次运行目录
```

已完成真实车内录像测试：

```bash
/workspace/envs/yolo11-fatigue/bin/python -u predict_media.py \
  --source '/workspace/fatigue_yolo11/samples/yawdd/YawDD dataset/Dash/Female/1-FemaleNoGlasses.avi' \
  --device auto
```

素材为 [YawDD](https://doi.org/10.21227/e1qm-hb90) 的车内仪表台录像，来源见 `samples/yawdd/source.json`。
本次使用完整 2741 帧、约 91.37 秒，置信度 0.50。结果目录为：
`runs/predictions/1-FemaleNoGlasses_20261124T063423Z_53116b56/`。

运行和完整解码验证通过，但检出效果较弱：104 帧有嘴部检测，2637 帧无任何检测；闭嘴框 89 个、张嘴框 15 个，没有检出眼睛。
这表明当前模型在整帧 640 输入配置下存在明显漏检，不能以原测试集的 mAP 推断此视频表现。
104/2741 是“至少有一个框的帧占比”，不是准确率或召回率。
该视频没有人工逐帧标注，也未核实与原训练集的来源独立性，因此不报告新准确率、疲劳识别率或误报率。
推理约 112.24 FPS，包含画框、逐帧日志与编码的完整处理约 80.68 FPS；模型哈希前后一致。

### 眼睛漏检的输入尺度对照

随后对 5 个相同视频帧对比整帧 640、1280、1920 以及手工人脸裁剪。
训练眼睛框宽度中位数约为 127–129 像素；示例视频帧中的眼睛框约为 53–56 像素。
第 882 帧整帧 640 没有超过 0.25 阈值的眼睛框；整帧 1920 在原置信度 0.50 下检出两只眼睛，置信度约 0.83 和 0.76。
手工人脸裁剪也恢复检出，说明对目标尺度的敏感性是本次漏检的重要因素。
放大推理尺寸不增加原图细节，而是改变模型接收到的目标尺度。人脸裁剪目前只是定位原因的实验，未实现自动驾驶员人脸跟踪。

保持原模型、置信度 0.50 和 NMS 不变的完整 1920 输入重跑：

```bash
/workspace/envs/yolo11-fatigue/bin/python -u predict_media.py \
  --source '/workspace/fatigue_yolo11/samples/yawdd/YawDD dataset/Dash/Female/1-FemaleNoGlasses.avi' \
  --config configs/inference.high_resolution.yaml --device auto
```

结果：`runs/predictions_high_resolution/1-FemaleNoGlasses_20261124T065224Z_e6a6c7e2/`。
完整处理 2741 帧，其中 2723 帧有至少一个眼睛检测框；含画框、日志和编码约 47.07 FPS。
这个数字是检出覆盖情况，不是准确率或召回率；仍有重复框和漏检，眼睛开闭判定也需要带人工标注的数据验证。
原始 640 配置和输出保留用于复核。逐帧对照、填充方式对照、训练标注抽样及结论见 `runs/diagnostics/eye_miss_20261124/`。

### 衣领误检处理：人脸引导的眼口检测

`face_guidance.py` 增加驾驶员人脸定位与空间过滤；`predict_media.py` 通过独立配置启用该模式：

```bash
cd /workspace/fatigue_yolo11
/workspace/envs/yolo11-fatigue/bin/python -u predict_media.py \
  --source '/workspace/fatigue_yolo11/samples/yawdd/YawDD dataset/Dash/Female/1-FemaleNoGlasses.avi' \
  --config configs/inference.face_guided.yaml --device auto
```

使用 OpenCV 官方 YuNet 预训练模型定位人脸及五个关键点，然后将人脸区域交给原有 `best.pt` 检测眼口。
YuNet 来源、哈希与许可证保存在 `models/yunet_source.json`、`models/YuNet.LICENSE`；眼口模型没有重训或修改。
裁剪输入大小为 800，置信度仍为 0.50。基线整帧模式与已有结果保留。

空间过滤规则集中在 `configs/inference.face_guided.yaml`：

- 在配置的驾驶员区域内选择主脸，后续用空间重叠关联；多个相近大小的人脸导致初始选择不明确时输出 UNKNOWN。驾驶员区域需要按摄像头安装位置校准。
- 每帧重新检测人脸；未找到或丢失空间关联时不给旧人脸区域补帧，不调用眼口推理，眼口均为 UNKNOWN。空间关联丢失后不会自动跳到远处乘客。
- 候选框必须位于人脸附近，并接近相应眼睛或嘴巴关键点；衣领等脸外候选被拒绝。
- 每个眼睛位置、嘴巴位置至多保留一个候选。相反类别的置信度差小于配置间隔时，该位置为 UNKNOWN。
- `image_left_eye`、`image_right_eye` 指画面左右；尚未映射成驾驶员解剖意义上的左右眼，不输出双眼疲劳聚合状态。

逐帧 `face_guidance` 字段保留选中人脸、裁剪范围、五点坐标、裁剪模型原始候选、每个候选的接收或拒绝原因，以及各位置的 UNKNOWN 状态。
运行目录另存 `source_code/` 代码快照。过滤后的嘴巴类别仍只表示单帧开闭，不直接认定打哈欠或疲劳。
人脸区域、几何阈值和冲突间隔是可调整的初始实验参数，尚未在不同摄像头、多人和遮挡数据上完成系统标注评测。

回归测试与实际运行检查：

```bash
/workspace/envs/yolo11-fatigue/bin/python tests/test_face_guidance.py
/workspace/envs/yolo11-fatigue/bin/python tests/verify_media_run.py --run-dir /某次实际输出目录
```

回归案例包括报告的第 1170 帧衣领误检：置信度 0.69 的脸外假嘴被拒绝，置信度 0.57 的真嘴保留；另有重复框、相反状态冲突、眼睛/嘴位置混淆、真实无人脸负例及避免关联到乘客的测试。

最终 800 裁剪配置完整跑通同一段 2741 帧视频，并通过逐帧证据和完整解码验证：
`runs/predictions_face_guided/1-FemaleNoGlasses_20261124T071047Z_c0b2b09b/`。
第 1170 帧衣领框消失，保留双眼和真实嘴部；`collar_before_after.jpg` 提供前后对照。
本机离线完整处理约 30.08 FPS，9 项回归测试通过，原眼口模型与 YuNet 哈希前后一致。
报告为 `face_guidance_report.json`，最新产物索引为 `face_guidance_latest.json`。
此结果验证了该案例的过滤行为，没有人工逐帧真值，不能据此宣称整个视频零误检。

## 第四项：独立疲劳时序分析

`fatigue_analyzer.py` 与 YOLO、OpenCV 和界面分离，通过带源时间戳的 `Observation` 接收空间过滤后的眼口状态。
所有时序、覆盖率、计数与报警阈值保存在 `configs/fatigue.yaml`，当前为初始实验参数，尚未完成标注数据校准。

分析规则：

- 画面左右两眼都可靠检出且状态一致时，才聚合为 OPEN 或 CLOSED；单眼缺失或状态不一致为 UNKNOWN。分别保留两眼连续闭眼时长。
- 连续闭眼时间使用源视频时间戳。未知帧、丢帧、超过最大间隔的样本都会打断连续性，不补算闭眼。
- PERCLOS 近似值使用滑动窗口中的“可确认慢闭眼时间 / 有效双眼观测时间”。短闭眼不进入慢闭眼分子；未知与转换间隔不进入分母。另报有效覆盖率，观测不足时不允许该指标触发报警。
- 时间区间采用保守约定：只有相邻帧状态一致且间隔有效时才计为已观测区间；跨状态转换的区间为 UNKNOWN；不外推最后一帧之后的时间。
- 按用户指定规则：连续有效张嘴严格超过 2 秒时立即判为一次打哈欠，生成 `YAWN_DETECTED`。同一次持续张嘴只计一次；闭嘴、UNKNOWN、丢帧或超时会打断当前区间。无需前后闭嘴确认，没有原先 8 秒上限或候选冷却；单次打哈欠不单独触发疲劳报警。
- 状态机为 UNKNOWN、NORMAL、WARNING、FATIGUED、RECOVERING。报警按源时间触发和冷却，恢复需要持续可靠的睁眼与低风险证据。UNKNOWN 不会清除已锁存的报警。

研究中的 PERCLOS 通常按眼睑闭合程度达到 80%–100% 的时间计算，并排除快速眨眼；四类模型没有测量眼睑闭合比例，因此本项目明确使用二元类别近似值。
参考：[NHTSA — Assessment of Drowsy Driver Algorithms](https://www.nhtsa.gov/sites/nhtsa.gov/files/drowsydr.pdf)。

回放已保存的真实视频检测日志：

```bash
cd /workspace/fatigue_yolo11
/workspace/envs/yolo11-fatigue/bin/python tests/test_fatigue_analyzer.py
/workspace/envs/yolo11-fatigue/bin/python -u analyze_trace.py \
  --detection-run runs/predictions_face_guided/1-FemaleNoGlasses_20261124T071047Z_c0b2b09b \
  --render-video
```

每次在 `runs/fatigue_analysis/` 生成独立目录：

- `fatigue_overlay.mp4`：从原始视频重绘检测框，加眼口状态、连续时长、PERCLOS 近似值、覆盖率、状态机和报警显示。
- `metrics.csv`、`analysis.jsonl`：逐帧数值、UNKNOWN、状态与事件引用。
- `events.jsonl`：闭眼/张嘴区间、打哈欠判定事件、状态变化、报警触发、冷却抑制、恢复及输入间断。
- `summary.json`：最长闭眼、最长张嘴、规则判定的打哈欠次数、报警时间及 UNKNOWN 观测量。
- `config.yaml`、`manifest.json`、`source_code/`：参数、输入检测日志哈希、模型哈希和代码快照。

`yawn_count` 是系统按上述持续张嘴规则判定的次数，`yawn_in_progress` 表示本次张嘴已达到判定条件且尚未结束。`confirmed_yawn_count` 和 `false_alarm_count` 未经人工真值验证时仍为 null，用于区分系统计数与人工确认结果。
本工具复用已保存的检测结果，回放速度不代表模型推理 FPS。下一步实时 `video_processor.py` 可逐帧复用同一个分析器，再整合摄像头和 PyQt5。

初版验证结果：19 项可控时序测试通过；真实视频检测日志的 2741 帧全部完成回放并完整解码。
产物：`runs/fatigue_analysis/20261124T073540Z_7c5fe0ab/`，最新索引 `fatigue_analysis_latest.json`，总报告 `fatigue_analyzer_report.json`。
该片在当前实验阈值下没有触发报警，672 帧的双眼聚合状态为 UNKNOWN；没有人工疲劳真值，零报警不代表零误报或零漏报。
上述初版产物沿用旧的候选规则，保留用于复核。当前配置已升级为连续张嘴超过 2 秒的判定规则；持续说话也可能符合该规则，后续通过人工事件标注评估误检情况。

### 中文显示

`visualization.py` 统一绘制视频文字：检测类别为“睁眼、闭眼、张嘴、闭嘴”，状态为“暂未见疲劳、疲劳预警、疲劳风险、恢复观察、无法判定”。
PERCLOS 显示为“闭眼时间占比（近似）”，有效观测不足显示为“数据积累中（有效观测不足）”。报警、覆盖率、时长、打哈欠计数及帧率单位也使用中文。
左右眼标签使用紧凑双行，减少相互遮挡。

中文使用 Noto Sans CJK 简体字体，来源、哈希和许可证保存在 `fonts/font_source.json`、`fonts/NotoSansCJK.LICENSE`；字体路径为 `fonts/NotoSansCJKsc-Regular.otf`。
回放时读取原始视频和原检测记录重绘，避免保留旧视频中已写入的英文文字。原始字段和状态编码保留在机器可读日志中，以便核对各版本判定结果。

### 当前打哈欠计数规则

配置项为 `mouth.yawn_open_s: 2.0`，严格使用“超过”，而非“大于或等于”：

- 连续张嘴恰好 2.0 秒：不计数。
- 连续张嘴 2.1 秒：立即计 1 次，无需等闭嘴。
- 同一次张嘴持续 10 秒：累计仍只增加 1 次。
- 闭嘴后再次连续张嘴超过 2 秒：再计 1 次。
- 漏检、遮挡或输入中断：停止当前计时，恢复后从零开始，不拼接两段张嘴时间。

界面显示“打哈欠次数、当前是否进行中、超过 2 秒的阈值”，事件记录保留区间起点、判定时间、来源帧和阈值。

## 视频逐帧处理入口

`video_processor.py` 将 OpenCV 读视频、人脸定位、原 YOLO11n 模型推理、空间过滤、疲劳分析及中文可视化接入同一逐帧循环，不依赖先前保存的检测日志。
配置入口为 `configs/video_processor.yaml`，分别引用 `configs/inference.face_guided.yaml` 和 `configs/fatigue.yaml`；模型与疲劳阈值继续独立维护。

```bash
cd /workspace/fatigue_yolo11
/workspace/envs/yolo11-fatigue/bin/python -u video_processor.py \
  --source '/workspace/fatigue_yolo11/samples/yawdd/YawDD dataset/Dash/Female/1-FemaleNoGlasses.avi' \
  --device auto
```

更换 `--source` 可分析自己的本地视频。`--max-frames 300` 处理前 300 帧；默认 0 完整处理。
在带图形桌面的环境可加 `--show` 同步预览，按 Q 或 Esc 停止并正常保存已处理视频。没有图形显示服务的服务器应保持默认离线保存模式；本机尚未验证图形窗口或摄像头。

输出目录 `runs/video_processing/视频名_时间_运行ID/` 包含：

- `fatigue_video.mp4`、`frame_*.jpg`：中文检测与疲劳状态；检测帧率与最近处理帧率分开显示。
- `detections.jsonl`：当前帧实际运行的检测框、人脸、原始候选与拒绝原因、源视频时间戳，以及解码/分析/绘制/写编码器的耗时。
- `analysis.jsonl`、`events.jsonl`、`metrics.csv`：同一帧的疲劳数值、打哈欠计数、报警与状态事件。
- `summary.json`：检测速度、模型前向速度、完整处理速度、检出情况、统计量和完整视频解码检查。
- `manifest.json`、三个 YAML 配置和 `source_code/`：源视频和模型哈希、实际配置、依赖版本、设备与代码快照。

完整处理速度包含解码、检测、分析、中文绘制、日志和编码收尾，排除模型加载及事后验证；不以纯模型前向速度冒充系统帧率。
后续界面可通过 `FramePacket` 回调获取同一帧的图像、检测和分析结果，并通过 `threading.Event` 请求停止，不跨线程直接操作 GUI。

时间统计始终使用源视频时间戳，不能用推理耗时推算闭眼或张嘴时长。非法、倒退或重复时间戳的帧只保留图像和检测证据，分析观测强制为 UNKNOWN；用于日志排序的推算时间明确标注，不能累积成哈欠或闭眼事件。

验证命令：

```bash
/workspace/envs/yolo11-fatigue/bin/python tests/test_video_processor.py
/workspace/envs/yolo11-fatigue/bin/python tests/verify_video_processor.py \
  --run-dir /某次视频处理结果目录
```

验证器逐帧独立重算分析结果与事件，并核对视频、CSV、帧号、哈希和 UNKNOWN 逻辑。无人工疲劳标注时仍不报告误报率或准确率。

2026-12-02 完整实测：`runs/video_processing/1-FemaleNoGlasses_20261202T012411Z_42a82971/`。
实际重新推理 2741 帧，分析数值与原日志回放逐帧一致，按超过两秒张嘴规则计数 3 次；42 项回归测试、真实无人脸负例和回调停止测试通过。
检测约 32.66 帧/秒，包含中文绘制、日志与编码的完整处理约 19.41 帧/秒，尚低于源视频约 30 帧/秒；录像输出保持源视频播放帧率，处理耗时约 141.24 秒。
原 `best.pt` 哈希保持不变。视频文件入口已完成，下一阶段为性能优化、带标注视频的阈值评估，再接摄像头与 PyQt5。
最新结果索引为 `video_processor_latest.json`，测试总报告为 `video_processor_report.json`。

### Windows 中文路径兼容与本机自录视频实测

Windows 且项目路径含中文（如 `D:\lerobot\论文\fatigue_yolo11`）时，OpenCV 4.11 的 `cv2.FaceDetectorYN.create` 和 `cv2.imwrite` 会因窄字符 `fopen` 无法处理非 ASCII 路径而失败。已做两处兼容，未改变模型与判定规则：

- `face_guidance.py` 新增 `YuNetDetector`：用 `cv2.dnn.readNetFromONNX` 读取模型内存字节，复刻 OpenCV `FaceDetectorYN` 的补齐、解码与 NMS。与原 `FaceDetectorYN` 在 5 个输入尺寸、多帧上逐项对比，最大绝对差约 1e-5；YuNet 哈希校验保持不变。
- `video_processor.py` 预览帧改用 `cv2.imencode` 编码后由 Python 写文件。

本机环境为项目内 `.venv`（torch 2.7.0+cpu、ultralytics 8.4.203、opencv-python 4.11.0.86、imageio-ffmpeg 0.8.1）。PowerShell 中先设置 `$env:PYTHONUTF8='1'` 再运行：

```powershell
.venv\Scripts\python.exe -u video_processor.py --source video\WIN_20261218_09_32_25_Pro.mp4 --device cpu
```

2026-12-18 完整处理该视频 1834 帧，结果目录
`runs/video_processing/WIN_20261218_09_32_25_Pro_20261218T021358Z_1fa7bdd9/`：
双眼一致的最长连续闭眼 0.56 秒、报警 0 次、打哈欠 3 次。
右眼在 43.12–47.07 秒连续闭眼 4.0 秒，但左眼全程 UNKNOWN，因 `both_eyes_agree` 聚合为 UNKNOWN 而未计时。
按「单眼可靠闭合、另一眼未确认睁开」离线重放会在 23.07 秒触发报警；该聚合规则尚未作为可选模式实现，默认保守行为保持不变。
详见该目录 `fatigue_report.md`。
