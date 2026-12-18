"""Application composition. All capture, writer and display resources are released."""
from contextlib import ExitStack
import logging
from .capture import VideoSource
from .detector import YOLODetector
from .logging_utils import AlertNotifier, SessionLogger
from .pipeline import FatiguePipeline
from .visualization import AnnotatedVideo, draw_overlay

LOG = logging.getLogger(__name__)


def run(config, max_frames=None, detector=None):
    # Optional detector injection lets an integration check exercise the real I/O loop.
    detector = detector if detector is not None else YOLODetector(config.model, config.resolve(config.model.weights))
    pipeline = FatiguePipeline(config)
    notifier = AlertNotifier(config.output.beep)
    processed = 0
    with ExitStack() as stack:
        source = stack.enter_context(VideoSource(config.capture, config.base_dir))
        session = stack.enter_context(SessionLogger(config, {
            "mode": "live" if source.is_live else "constant_fps_video",
            "input_fps": source.fps if not source.is_live else None,
            "timebase": "monotonic_wall_clock" if source.is_live else "frame_index_divided_by_fps",
            "model_names": getattr(detector, "names", None),
            "detector_type": type(detector).__name__,
        }))
        LOG.info("Session output: %s", session.directory)
        if config.output.display:
            import cv2
            stack.callback(cv2.destroyAllWindows)
        writer = None
        if config.output.save_video:
            writer = AnnotatedVideo(session.directory / "annotated.mp4",
                                    config.output.video_fps if source.is_live else source.fps)
            stack.callback(writer.close)
        while max_frames is None or processed < max_frames:
            packet = source.read()
            if packet is None:
                break
            detections = detector.infer(packet.image)
            result = pipeline.analyze(detections, packet.image.shape, packet.timestamp)
            session.record(packet.index, result)
            notifier.update(result.decision)
            processed += 1
            if config.output.display or writer:
                image = draw_overlay(packet.image, result, config.aggregation.driver_roi)
                if writer:
                    writer.write(image)
                if config.output.display:
                    cv2.imshow("Driver Fatigue Research Prototype", image)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
        if processed == 0:
            raise RuntimeError("No frames decoded. Check video format or capture source.")
        LOG.info("Processed %d frames", processed)
        return session.directory
