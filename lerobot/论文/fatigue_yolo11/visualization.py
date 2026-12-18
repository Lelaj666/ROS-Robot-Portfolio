"""Shared Chinese rendering for detector previews and temporal analysis videos."""
from functools import lru_cache
import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_PATH = Path(__file__).resolve().parent / "fonts/NotoSansCJKsc-Regular.otf"
DETECTION_FOOTER_HEIGHT = 64
FATIGUE_PANEL_HEIGHT = 208
CLASS_NAMES = {"closed_eye": "闭眼", "open_eye": "睁眼",
               "closed_mouth": "闭嘴", "open_mouth": "张嘴"}
FATIGUE_NAMES = {"NORMAL": "暂未见疲劳", "WARNING": "疲劳预警",
                 "FATIGUED": "疲劳风险", "RECOVERING": "恢复观察", "UNKNOWN": "无法判定"}
COLORS = {"closed_eye": (255, 100, 100), "closed_mouth": (220, 200, 30),
          "open_eye": (240, 240, 240), "open_mouth": (80, 230, 50)}


@lru_cache(maxsize=32)
def font(size):
    if not FONT_PATH.is_file():
        raise FileNotFoundError(f"缺少中文字体：{FONT_PATH}")
    return ImageFont.truetype(str(FONT_PATH), size)


def font_info():
    return {"path": str(FONT_PATH), "sha256": hashlib.sha256(FONT_PATH.read_bytes()).hexdigest(),
            "license": str(FONT_PATH.parent / "NotoSansCJK.LICENSE"), "locale": "zh-CN"}


def observed_name(state, mouth=False):
    return {"OPEN": "张开" if mouth else "睁开", "CLOSED": "闭合", "UNKNOWN": "未知"}.get(state, "未知")


def seconds(value):
    return "未知" if value is None else f"{value:.2f} 秒"


class Canvas:
    def __init__(self, frame):
        self.image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        self.draw = ImageDraw.Draw(self.image)

    def text(self, position, value, color=(230, 230, 230), size=20, max_width=None):
        chosen = font(size)
        if max_width is not None:
            while size > 10 and self.draw.textlength(value, font=chosen) > max_width:
                size -= 1
                chosen = font(size)
        self.draw.text(position, value, font=chosen, fill=tuple(color[::-1]), anchor="lt")

    def rectangle(self, xyxy, color, width=2, fill=False):
        kwargs = {"fill": tuple(color[::-1])} if fill else {"outline": tuple(color[::-1]), "width": width}
        self.draw.rectangle(xyxy, **kwargs)

    def frame(self):
        return cv2.cvtColor(np.asarray(self.image), cv2.COLOR_RGB2BGR)


def detection_lines(record):
    timestamp = record.get("source_timestamp_s")
    time_text = f"{timestamp:.2f} 秒" if timestamp is not None else "图片"
    wall_ms = record.get("predict_wall_ms", 0)
    fps = 1000 / wall_ms if wall_ms else 0
    first = f"YOLO11n｜帧号 {record['frame_index']}｜{time_text}｜检测 {fps:.1f} 帧/秒"
    if "recent_processing_fps" in record:
        processing = record["recent_processing_fps"]
        processing_text = "统计中" if processing is None else f"{processing:.1f}帧/秒"
        first = f"YOLO11n｜{time_text}｜检测 {fps:.1f}帧/秒｜处理 {processing_text}"
    count = len(record["detections"])
    second = f"眼口检测：有效框 {count} 个" if count else "眼口检测：未检出有效目标（未知）"
    guidance = record.get("face_guidance")
    if guidance:
        status = "已定位" if guidance["status"] == "FOUND" else "未定位"
        second += f"｜人脸：{status}｜原始候选 {len(guidance['raw_detections'])} 个"
    return first, second


def render_detections(frame, record):
    height, width = frame.shape[:2]
    image = cv2.copyMakeBorder(frame, 0, DETECTION_FOOTER_HEIGHT, 0, 0,
                              cv2.BORDER_CONSTANT, value=(24, 24, 24))
    canvas = Canvas(image)
    occupied = []
    guidance = record.get("face_guidance")
    if guidance and guidance.get("selected_face"):
        face = [round(v) for v in guidance["selected_face"]["xyxy"]]
        canvas.rectangle(face, (180, 180, 180), width=1)
        canvas.text((max(0, face[0]), max(0, face[1] - 22)), "驾驶员人脸", color=(210, 210, 210), size=16)
    for detection in record["detections"]:
        box = [round(v) for v in detection["xyxy"]]
        color = COLORS.get(detection["class_name"], (230, 230, 230))
        canvas.rectangle(box, color)
        class_name = CLASS_NAMES.get(detection['class_name'], '未知')
        size = min(18, max(12, width // 35))
        if detection['class_name'] in ('open_eye', 'closed_eye'):
            # Two compact lines fit over a small eye without hiding its neighbor.
            size = min(size, 16)
            label_lines = [(class_name, size), (f"{detection['confidence']:.2f}", size - 2)]
            label_height = 2 * size + 6
        else:
            label_lines = [(f"{class_name} {detection['confidence']:.2f}", size)]
            label_height = size + 6
        label_width = min(width, round(max(canvas.draw.textlength(text, font=font(text_size))
                                         for text, text_size in label_lines)) + 8)
        x = max(0, min(box[0], width - label_width))
        preferred = [max(0, box[1] - label_height), min(height - label_height, box[3] + 2),
                     max(0, box[1] - 2 * label_height)]
        chosen = None
        for y in preferred:
            candidate = (x, y, x + label_width, y + label_height)
            if not any(candidate[0] < b[2] and candidate[2] > b[0]
                       and candidate[1] < b[3] and candidate[3] > b[1] for b in occupied):
                chosen = candidate
                break
        chosen = chosen or (x, preferred[0], x + label_width, preferred[0] + label_height)
        occupied.append(chosen)
        canvas.rectangle(chosen, color, fill=True)
        text_y = chosen[1] + 2
        for text, text_size in label_lines:
            canvas.text((chosen[0] + 4, text_y), text, color=(15, 15, 15), size=text_size)
            text_y += text_size + 2
    for i, line in enumerate(detection_lines(record)):
        canvas.text((10, height + 8 + i * 27), line, size=18, max_width=width - 20)
    return canvas.frame()


def fatigue_lines(result):
    p = result["perclos_proxy"]
    value = "未知" if p["value"] is None else f"{100 * p['value']:.1f}%"
    ready = "可用于判定" if p["ready"] else "数据积累中（有效观测不足）"
    if "yawn_count" in result:
        yawn_status = "进行中" if result["yawn_in_progress"] else "未知" if result["mouth"] == "UNKNOWN" else "未触发"
        yawn_text = (f"打哈欠：{result['yawn_count']} 次｜当前：{yawn_status}"
                     f"｜阈值：＞{result['yawn_rule_threshold_s']:g}秒")
    else:
        # Existing historical replay records still use the previous schema.
        yawn_text = f"打哈欠候选：{result['yawn_candidate_count']} 次（未确认）"
    return [
        f"疲劳状态：{FATIGUE_NAMES[result['fatigue_state']]}　报警：{'已触发' if result['alarm_active'] else '关闭'}",
        f"左眼：{observed_name(result['image_left_eye'])}　右眼：{observed_name(result['image_right_eye'])}　综合：{observed_name(result['eyes'])}",
        f"连续闭眼：{seconds(result['continuous_closed_s'])}　嘴巴：{observed_name(result['mouth'], mouth=True)}",
        f"连续张嘴：{seconds(result['mouth_open_s'])}　闭眼时间占比（近似）：{value}",
        f"有效观测覆盖率：{100 * p['valid_fraction']:.1f}%　有效时长：{p['valid_eye_s']:.1f} 秒",
        f"统计状态：{ready}",
        yawn_text,
    ]


def render_fatigue_panel(frame, result):
    height, width = frame.shape[:2]
    image = cv2.copyMakeBorder(frame, 0, FATIGUE_PANEL_HEIGHT, 0, 0,
                              cv2.BORDER_CONSTANT, value=(25, 25, 25))
    canvas = Canvas(image)
    color = {"NORMAL": (100, 230, 100), "WARNING": (0, 190, 255),
             "FATIGUED": (80, 80, 255), "RECOVERING": (100, 200, 255),
             "UNKNOWN": (190, 190, 190)}[result["fatigue_state"]]
    if result["alarm_active"]:
        canvas.rectangle((0, 0, width - 1, image.shape[0] - 1), (0, 0, 255), width=3)
    for i, line in enumerate(fatigue_lines(result)):
        canvas.text((10, height + 9 + i * 28), line, color=color if i == 0 else (230, 230, 230),
                    size=20, max_width=width - 20)
    return canvas.frame()
