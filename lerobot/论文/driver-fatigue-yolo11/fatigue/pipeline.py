"""UI-independent processing boundary; suitable for a future PyQt worker thread."""
from dataclasses import dataclass
from .aggregation import StateAggregator
from .config import AppConfig
from .metrics import MetricsEngine
from .state import FatigueLogic
from .types import Decision, Detection, Metrics, Observation


@dataclass(frozen=True)
class AnalysisResult:
    observation: Observation
    metrics: Metrics
    decision: Decision
    detections: list[Detection]


class FatiguePipeline:
    def __init__(self, config: AppConfig):
        self.aggregator = StateAggregator(config.aggregation, config.model.classes, config.model.confidence)
        self.metrics = MetricsEngine(config.metrics)
        self.logic = FatigueLogic(config.fatigue)

    def analyze(self, detections: list[Detection], frame_shape, timestamp: float) -> AnalysisResult:
        observation = self.aggregator.aggregate(detections, frame_shape)
        metrics = self.metrics.update(timestamp, observation)
        return AnalysisResult(observation, metrics, self.logic.update(metrics), detections)
