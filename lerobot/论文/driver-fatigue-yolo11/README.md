# 基于 YOLO11n 的驾驶员疲劳检测：本科毕设工程骨架

可接入你自己训练好的 `best.pt`，完成摄像头/视频检测、眼口状态聚合、时间窗口指标、疲劳状态、画面标注与日志保存。采用 Ultralytics 官方命名 **YOLO11n**（常称 YOLOv11n）。当前交付为命令行 + OpenCV 窗口，已留出后续 PyQt 界面的处理接口。

**不包含模型权重、训练数据或真实检测准确率报告。不会在权重缺失时替换或下载通用模型。此项目是教学研究原型，不是经过认证的安全系统，不能替代驾驶员注意力、实际休息或车辆安全设备。**

## 1. Windows 快速开始

建议使用 Windows 10/11、64 位 Python 3.11，先使用 CPU。解压 ZIP 后，在包含 `run.py` 的目录打开 PowerShell。以下命令直接使用虚拟环境中的 Python，无需激活脚本或修改 PowerShell 执行策略。

```powershell
cd "C:\你的解压目录\driver-fatigue-yolo11"
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` 给出依赖范围，未锁定完整传递依赖。成功安装并完成实测后，可为论文实验另存环境版本：

```powershell
.\.venv\Scripts\python.exe -m pip freeze > environment-lock.txt
```

### 不需要权重的检查

```powershell
.\.venv\Scripts\python.exe run.py --check-config
.\.venv\Scripts\python.exe run.py --smoke
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

上述三项只需要 Python 标准库，也可以在安装第三方依赖前运行。`--smoke` 输入人工构造的检测框，默认配置下应报告 220 帧、四种状态、眨眼事件与疑似哈欠事件。**它验证程序逻辑，不验证 YOLO 检测效果。** 更改阈值、类别映射或 ROI 后，演示结果可能变化；回归测试针对附带的默认配置。

### 接入自己的权重与摄像头

1. 将自己训练好的四类目标检测权重放到 `weights/best.pt`。
2. 检查 `config.json` 中的 `model.classes` 与权重里的名称完全一致。
3. 单独验证模型，再启动摄像头：

```powershell
.\.venv\Scripts\python.exe run.py --check-model
.\.venv\Scripts\python.exe run.py --source 0
```

按 `Q` 或 `Esc` 退出画面，或在终端按 `Ctrl+C`。默认输出到 `runs/` 下的独立会话目录。若摄像头索引不对，尝试 `--source 1`，并检查 Windows 摄像头权限和是否被其他程序占用。

### 使用视频

```powershell
.\.venv\Scripts\python.exe run.py --source "data/sample.mp4"
.\.venv\Scripts\python.exe run.py --weights "D:\你的模型\best.pt" --source "D:\视频\驾驶员.mp4"
.\.venv\Scripts\python.exe run.py --source "data/sample.mp4" --no-display --max-frames 300
```

也可以编辑 `capture.source`：摄像头使用 JSON 整数 `0`，视频使用字符串 `"data/sample.mp4"`。配置文件内 Windows 路径使用 `D:/videos/test.mp4` 或双反斜杠 `D:\\videos\\test.mp4`。支持 RTSP/HTTP(S) 实时流，但打开及读取的阻塞时间取决于 OpenCV 后端，尚无自动重连机制。

所有**相对**权重、视频、输出路径均以配置文件所在目录为基准，命令行覆盖的相对路径也遵循此规则。

```powershell
.\.venv\Scripts\python.exe run.py --config "D:\实验\config.json" --source "videos/test.mp4"
```

此时视频路径为 `D:\实验\videos\test.mp4`。`--check-config` 仅检查设置与阈值；`--check-model` 才实际打开模型并检查类别。配置未知字段、重复类别名称、非法范围和倒置阈值会报错。

## 2. 项目结构

```text
driver-fatigue-yolo11/
├── run.py                    # 最小入口，也支持 python -m fatigue
├── config.json               # 权重、输入、置信度、ROI、阈值、输出
├── requirements.txt
├── README.md
├── VERIFICATION.md            # 本次交付验证记录与未验证部分
├── fatigue/
│   ├── config.py             # 配置加载、类型/范围校验
│   ├── types.py              # 检测框、观测、指标、决策数据结构
│   ├── detector.py           # YOLO 加载、类别表校验、推理适配
│   ├── capture.py            # 摄像头/视频读取与时间基准
│   ├── aggregation.py        # 单驾驶员 ROI 内眼口状态聚合
│   ├── metrics.py            # 连续时长、PERCLOS、眨眼、疑似哈欠
│   ├── state.py              # 数据质量门控、疲劳决策、恢复延时
│   ├── pipeline.py           # 可供后续 GUI 调用的独立处理接口
│   ├── visualization.py      # 画面叠加与可选 MP4 输出
│   ├── logging_utils.py      # CSV、JSONL、配置快照与可选提示音
│   ├── app.py                # 资源管理与主处理循环
│   ├── cli.py                # 命令行参数
│   ├── smoke.py              # 无第三方依赖的人工序列检查
│   ├── __init__.py
│   └── __main__.py
├── tests/                    # 可直接运行的标准库回归检查
├── tools/smoke_video.py       # 可选真实 OpenCV 视频读写/标注检查
├── weights/README.md          # 用户放入 best.pt，未附权重
├── data/README.md             # 用户视频目录，未附数据
└── runs/                     # 运行后输出目录
```

数据流：`VideoSource → YOLODetector → StateAggregator → MetricsEngine → FatigueLogic → overlay/CSV/events`。

## 3. 类别配置与单驾驶员假设

语义键固定为以下四项，值是模型实际保存的名称：

```json
"classes": {
  "open_eye": "open_eye",
  "closed_eye": "closed_eye",
  "open_mouth": "open_mouth",
  "closed_mouth": "closed_mouth"
}
```

例如，模型中名称是 `eye_open`，就把 `open_eye` 的值改成 `eye_open`。四个值必须互不相同，模型必须恰好包含这四类。程序按权重的 `model.names` 解析 ID，**不假定训练时的 ID 顺序**。通用 COCO 权重、分类模型、缺少类别或多出类别都会被拒绝。程序验证检测任务和类别表，不能仅凭文件名保证权重确实来自 YOLO11n；网络规模请核对你自己的训练配置。

`aggregation.driver_roi` 为全图归一化坐标 `[x1,y1,x2,y2]`，默认 `[0,0,1,1]`。检测框中心位于该区域内才参与状态计算；ROI 不是人脸检测器，也不会自动跟随驾驶员。建议固定摄像头，并把 ROI 收紧到唯一驾驶员的脸部，避免乘客与背景干扰。为便于诊断，画面仍绘制模型返回的全部框，ROI 外的框不参与指标。

聚合规则：

- 默认眼睛允许 1–2 个框，嘴巴允许 1 个框；眼口分别计算。
- 同一部位只有一种状态时采用该状态；`open_eye` 与 `closed_eye` 同时出现则眼部为 `unknown`。
- 无框、冲突或数量超限均为 `unknown`。低置信度、非法框或非配置类别不作为有效观测。
- 默认一只可见眼即可产生眼部状态；若数据按左右眼分别标注且希望两只眼都可见，将 `min_eye_detections` 改为 2。
- 数量上限必须符合你的标注规范。若数据集将双眼标成一个整体框，应相应调整数量；不能把检测框数量当成人数。

本项目没有人脸身份关联、左右眼配对、跨帧跟踪或多驾驶员分离。即使同一 ROI 内只有少量框，也可能来自不同人或重复检测。规则只做保守过滤，不能证明关联正确。

## 4. 时间与指标的精确定义

所有时长使用**秒**；PERCLOS 与覆盖率是 `[0,1]` 的比例。采样间隔超过 `max_sample_gap_seconds` 时，中断连续时长与眨眼序列，缺口不累计为有效眼部时间。

| 指标 | 当前实现 |
|---|---|
| 连续闭眼 | 从首次观测为 `closed` 的采样点开始，到当前采样点；`open`、`unknown` 或大间隔会重置 |
| 有效眼部时间 | 最近时间窗内相邻两个眼部采样均已知、且间隔未超限的区间总时长 |
| PERCLOS 代理值 | `闭眼区间时长 / 有效眼部区间时长`；无有效时间时为 `None`，CSV 留空 |
| 眼部覆盖率 | `有效眼部时间 / min(窗口长度, 当前时间-首次采样时间)`；首帧为 0 |
| 眨眼 | 完整 `open → closed → open`，闭眼持续 0.08–0.8 秒计一次；开机时已闭眼或中间未知不计 |
| 疑似哈欠 | 连续张嘴达到 1.5 秒计一次，同一张嘴过程只计一次，确认闭嘴后才允许下一次 |
| 窗口事件数 | 最近 60 秒内的眨眼/疑似哈欠事件数；不是累计总数，也不是启动时外推的每分钟频率 |

有效相邻采样之间的区间归给**前一采样状态**，例如 `closed(t=1.0) → open(t=1.1)` 会把这 0.1 秒归为闭眼。未知端点所在区间整体排除；时间窗左边界穿过某区间时只统计交集时长。事件时间等于它被确认的采样时间，窗口保留 `(t-window, t]` 内的事件。

嘴部 `unknown` 或大间隔会中断连续张嘴时长，但不会让已经计数的张嘴事件重新计数，直到再次观测到闭嘴。未计数的过程在中断后需要重新满足完整持续时间。

**这里的 PERCLOS 是类别标签导出的代理指标**：没有测量眼睑遮挡百分比，也未剔除短眨眼；不能等同于严格定义的生理 PERCLOS。说话、唱歌也可能产生持续张嘴，输出名称因此使用 `yawn_like`/疑似哈欠，而不是已确认的哈欠。

### 视频和摄像头的时间基准

- 本地视频使用 `frame_index / FPS`，逐帧分析，不按推理耗时累计。离线运行可以比播放更快或更慢。
- 本版本假设**恒定帧率视频**。不使用解码器 PTS，变帧率视频请先转恒定帧率，或后续更换时间戳适配器。FPS 为 0/非有限值时需要填写 `capture.video_fps_override`；填写正确 FPS 是使用者的责任。
- 摄像头/实时流使用取帧后的单调时钟。推理过慢、取帧延迟或缓冲会影响观测时间和报警延迟，无法恢复传感器曝光时刻。
- 若帧率低于 2 FPS，或 CPU 推理使间隔经常超过默认 0.5 秒，连续时长会频繁中断。应先改善速度，再结合实际采样率调整间隔上限；过大的上限会跨越真实不可观测时段。
- 文件读取失败按 EOF 结束；OpenCV `read()` 无法在此处可靠区分正常结尾与损坏截断。实时源读取失败则报错退出。
- 保存本地视频时采用输入 FPS；保存实时源时采用 `output.video_fps` 固定帧率。实时源处理不稳定时，输出视频播放时长可能不同于真实经过时间，以 CSV 时间为准。输出不包含原视频音轨。

## 5. 疲劳状态逻辑与默认阈值

阈值均为**待验证的启发式初值**，不是临床或道路安全判据。

| 设置 | 默认值 | 用途 |
|---|---:|---|
| `model.confidence` / `model.iou` | 0.35 / 0.45 | 检测置信度和 NMS IoU |
| `model.image_size` / `model.device` | 640 / cpu | 模型输入尺寸和运行设备 |
| `metrics.window_seconds` | 60 秒 | PERCLOS 与事件统计窗口 |
| `metrics.max_sample_gap_seconds` | 0.5 秒 | 可连续连接的最大采样间隔 |
| `metrics.blink_min_seconds` / `blink_max_seconds` | 0.08 / 0.8 秒 | 眨眼持续时间范围 |
| `metrics.yawn_min_seconds` | 1.5 秒 | 疑似哈欠持续张嘴时间 |
| `fatigue.closure_warning_seconds` / `closure_severe_seconds` | 1.5 / 2.5 秒 | 连续闭眼的预警/严重阈值 |
| `fatigue.perclos_warning` / `perclos_severe` | 0.25 / 0.40 | PERCLOS 的预警/严重阈值 |
| `fatigue.min_valid_eye_seconds` | 10 秒 | 使用窗口指标所需的最小有效眼部时长 |
| `fatigue.min_eye_coverage` | 0.60 | 使用窗口指标所需的覆盖率 |
| `fatigue.yawn_warning_count` | 3 次/窗口 | 重复疑似哈欠触发预警 |
| `fatigue.recovery_seconds` | 3 秒 | 降低疲劳级别前等待的持续恢复时间 |

从所有可用证据中取最高级别：

1. 已知眼部连续闭眼达到 2.5 秒 → `severe`；达到 1.5 秒 → `warning`。这条规则在窗口尚未积累 10 秒数据时也可触发。
2. 眼部当前已知、当前无大采样缺口、有效时长和覆盖率满足要求时，才使用 PERCLOS 与疑似哈欠窗口阈值；PERCLOS ≥0.40 为严重，≥0.25 或疑似哈欠 ≥3 次为预警。
3. 无闭眼证据，且眼部数据质量不足或当前为未知 → `insufficient_data`；质量足够且无触发项 → `normal`。
4. 升级立即发生，降级需持续满足较低级别 3 秒；出现未知/数据不足立即显示 `insufficient_data` 并清除恢复计时。此实现不锁存先前的报警，历史报警保留在事件日志。

`normal` 只表示眼部数据达到当前规则要求且没有触发项，不表示所有部位都可见或驾驶安全。嘴部未知仍可由有效眼部指标产生状态。眨眼数目前只记录，未设置“眨眼少就疲劳”的未经验证规则。

## 6. 输出与可选提示音

`output.display` 控制窗口；`--no-display` 可临时关闭。`output.save_video=true` 时保存标注 MP4；默认关闭，避免无意生成大量视频。`output.beep=true` 时，Windows 在进入预警/严重状态时尝试系统提示音，真实时间 5 秒内最多一次；日志和画面始终独立工作。

```text
runs/<UTC时间_随机后缀>/
├── config.snapshot.json  # 包含命令行覆盖后的配置
├── metadata.json         # 输入 FPS、时间基准、模型类别等
├── metrics.csv           # 每帧时间、状态、连续时长、窗口指标、观测原因
├── events.jsonl          # 状态变化与眨眼/疑似哈欠事件
└── annotated.mp4         # 仅 save_video=true 时生成
```

CSV 为带 BOM 的 UTF-8，方便 Windows Excel 打开。`timestamp` 是相对输入时间，不是北京时间；会话目录用 UTC 命名。计数属于滑动窗口，完整事件总数可从 `events.jsonl` 中统计。`eye_reason` / `mouth_reason` 可用于排查漏检、冲突与数量问题。视频与日志仅保存在配置的本地目录。

## 7. 检查、调试与后续开发

安装 OpenCV 与 NumPy 后，还可以运行真正的视频读写检查：

```powershell
.\.venv\Scripts\python.exe tools/smoke_video.py
```

该脚本生成临时人工视频，注入人工检测框，走完整取帧、时间分析、标注、CSV、事件日志和 MP4 保存流程，再重新解码 MP4 验证 220 帧。结果保存在 `runs/`。脚本不调用 YOLO、不需要 `best.pt`、不测试真实摄像头或检测准确率。

常见问题：

- 权重不存在：把真实模型放到指定位置，不要创建空的 `best.pt`；本项目不会自动训练模型。
- 类别不匹配：先运行 `--check-model`，按权重名称修改四个映射值；不要通过强制改 ID 绕过检查。
- 无法打开视频：检查路径、解码器与文件是否损坏。视频 FPS 错误时修正 `video_fps_override`。
- 没有窗口/GUI 报错：确认安装的是 `opencv-python`，避免与 `opencv-python-headless` 混装；也可先使用 `--no-display`。
- 长期显示 `insufficient_data`：检查检测框、ROI、置信度、眼部冲突、有效时长、覆盖率与采样间隔，而不是把未知状态强行改为睁眼。
- GPU：先完成 CPU 验证，再按 PyTorch 官方安装方式选择与你的驱动匹配的构建，将 `model.device` 改为 `"0"`。没有配置 CUDA 不影响 CPU 运行。

后续 PyQt 接入点：在工作线程里调用 `YOLODetector.infer(frame)`，再调用 `FatiguePipeline.analyze(detections, frame.shape, timestamp)`，把 `AnalysisResult` 通过信号发回界面主线程。`draw_overlay` 可复用；本项目没有实现 PyQt 窗口，也没有引入 PyQt 依赖。

论文实验建议分别评估四类检测的精确率/召回率、遮挡/夜间表现、时间事件误报漏报、端到端延迟与实际 FPS；按驾驶员划分训练/验证/测试，使用验证集调整阈值，再在独立测试集报告结果。软件冒烟检查通过不能替代这些实验。

## 8. 已知局限

- **单驾驶员关联**：手动 ROI 及框数量规则不能替代人脸检测、身份跟踪或跨部位关联，多人和移动脸部仍可能误判。
- **遮挡与未知**：眼镜反光、墨镜、转头、暗光、遮挡及漏检会降低覆盖率；未知不算睁眼，不计入有效眼部时间，也不能证明没有疲劳。
- **观测分辨率**：短于采样间隔的眨眼可能完全丢失；状态持续时间只精确到采样粒度，错误标签也会污染时间指标。
- **启发式阈值**：阈值没有基于你自己的驾驶员数据标定，没有临床有效性或道路可靠性保证；张嘴不等于哈欠，闭眼标签不是严格生理 PERCLOS。
- **系统范围**：没有训练器、自动人脸跟踪、多路视频管理、自动断线重连、经验证的实车报警策略或认证流程。

## 9. 上游接口参考

推理适配使用官方 `YOLO(...).predict(...)`、`model.names` 与 `Results.boxes`；采集使用 OpenCV `VideoCapture`。接口参考：

- [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/)
- [Ultralytics Python 预测与结果对象](https://docs.ultralytics.com/modes/predict/)
- [OpenCV VideoCapture](https://docs.opencv.org/4.x/d8/dfe/classcv_1_1VideoCapture.html)
- [PyTorch 安装选择器](https://pytorch.org/get-started/locally/)

依赖的软件许可仍由各上游项目规定。项目不随包分发第三方模型权重。
