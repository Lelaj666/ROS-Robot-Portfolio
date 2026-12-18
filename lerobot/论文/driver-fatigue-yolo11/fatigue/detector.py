"""Ultralytics boundary; never substitutes or downloads a default model."""
from pathlib import Path
from .config import ModelConfig, validate_class_mapping
from .types import Detection


def validate_model_names(names, mapping):
    validate_class_mapping(mapping)
    if isinstance(names, dict):
        if set(names) != set(range(len(names))):
            raise ValueError("Model class IDs must be contiguous integers starting at zero")
        ordered = [names[i] for i in range(len(names))]
    elif isinstance(names, (list, tuple)):
        ordered = list(names)
    else:
        raise ValueError("Model does not expose a supported class-name table")
    if any(not isinstance(n, str) for n in ordered) or len(ordered) != 4 or len(set(ordered)) != 4:
        raise ValueError("Expected exactly four unique detection class names")
    if set(ordered) != set(mapping.values()):
        raise ValueError(f"Model classes {ordered!r} do not match configured names {list(mapping.values())!r}")
    return dict(enumerate(ordered))


class YOLODetector:
    def __init__(self, config: ModelConfig, weights: Path):
        # Checking first prevents Ultralytics from downloading weights by model name.
        if not weights.is_file():
            raise FileNotFoundError(f"Weights not found: {weights}. Supply your trained four-class best.pt.")
        if weights.suffix.lower() != ".pt":
            raise ValueError("This skeleton expects a local Ultralytics detection .pt checkpoint")
        from ultralytics import YOLO
        self.config = config
        self.model = YOLO(str(weights))
        if self.model.task != "detect":
            raise ValueError(f"Expected a detection checkpoint; found task={self.model.task!r}")
        self.names = validate_model_names(self.model.names, config.classes)

    def infer(self, frame) -> list[Detection]:
        results = self.model.predict(source=frame, conf=self.config.confidence,
                                     iou=self.config.iou, imgsz=self.config.image_size,
                                     device=self.config.device, verbose=False, save=False)
        boxes = results[0].boxes
        if boxes is None:
            return []
        # Transfer once, rather than synchronizing the GPU separately for every box.
        xyxy = boxes.xyxy.cpu().tolist()
        scores = boxes.conf.cpu().tolist()
        ids = boxes.cls.cpu().tolist()
        return [Detection(self.names[int(cls)], float(score), tuple(map(float, coords)))
                for coords, score, cls in zip(xyxy, scores, ids)]
