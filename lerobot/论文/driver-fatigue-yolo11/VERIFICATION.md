# 交付验证记录

验证日期：2026-11-12（Asia/Shanghai）。

| 项目 | 结果 |
|---|---|
| Python | Windows / Python 3.11.9 |
| `python -m unittest discover -s tests -v` | 34 项测试全部通过；包括配置非法值子案例 |
| `python run.py --check-config` | 通过，无需权重 |
| `python run.py --smoke` | 220 个合成采样；出现四种状态；检测到眨眼与疑似哈欠；结尾未知被判为数据不足 |
| `python run.py --help` | 参数帮助正常输出 |
| `tools/smoke_video.py` | 真实 OpenCV 视频 I/O 检查通过：输入 220 帧，CSV 220 行，四种状态，1 次眨眼，1 次疑似哈欠 |
| 输出 MP4 | 成功重新解码 220 帧，分辨率 640×360 |
| CSV / JSONL / 配置快照 | 标准库测试通过；集成检查成功写入本地会话目录 |
| YOLO 适配层 | 使用模拟 Ultralytics 结果对象检查类别表、坐标与类别转换；缺失权重不会触发默认模型下载 |

视频 I/O 验证使用 OpenCV 4.14.0（发行包 4.14.0.94）、NumPy 2.4.6。临时验证依赖放在交付工程之外；ZIP 不包含虚拟环境、这些依赖、临时视频或运行缓存。依赖安装命令见 README。

**尚未实测：** 用户训练好的 `best.pt`、真实 YOLO 推理、真实摄像头、GUI 窗口、Windows 提示音、CUDA、网络流或真实驾驶员数据。交付时没有用户权重，因此无法声称模型精度、端到端 FPS 或真实疲劳识别效果已经验证。未运行完整 `requirements.txt` 环境中的 YOLO 检查；安装环境后请先执行 `--check-model`。

附带的是命令行/OpenCV 原型和后续 GUI 接口，没有实现 PyQt 界面。所有阈值仍需独立数据验证；本工程不是经过认证的安全系统。
