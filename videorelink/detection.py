"""YOLO detections used to guide scene-graph extraction."""

from pathlib import Path

from .types import Detection, Event


def detect_events(events: list[Event], model_path: str | Path,
                  *, confidence: float = 0.25, device: str | None = None) -> list[list[Detection]]:
    """Run one detector pass per event and return detections in event order.

    Detector outputs guide scene-graph extraction. Any visual region returned by
    the scene-graph model must refer to a frame in the current event.
    """
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError("install ultralytics to run object detection") from error
    detector = YOLO(str(model_path))
    outputs: list[list[Detection]] = []
    for event in events:
        event_detections: list[Detection] = []
        for frame in event.frames:
            result = detector.predict(frame.image, conf=confidence, device=device, verbose=False)[0]
            boxes = result.boxes
            if boxes is None:
                continue
            names: dict[int, str] = result.names
            for index, (box, cls, score) in enumerate(zip(
                boxes.xyxy.cpu().tolist(), boxes.cls.cpu().tolist(), boxes.conf.cpu().tolist()
            )):
                width, height = frame.image.shape[1], frame.image.shape[0]
                x1, y1, x2, y2 = map(float, box)
                x1, x2 = sorted((max(0.0, min(x1, width)), max(0.0, min(x2, width))))
                y1, y2 = sorted((max(0.0, min(y1, height)), max(0.0, min(y2, height))))
                if x2 <= x1 or y2 <= y1:
                    continue
                event_detections.append(Detection(
                    detection_id=f"{frame.frame_id}:D{index:03d}",
                    frame_id=frame.frame_id,
                    timestamp=frame.timestamp,
                    label=str(names[int(cls)]),
                    bbox=(x1 / width, y1 / height, x2 / width, y2 / height),
                    score=float(score),
                ))
        outputs.append(event_detections)
    return outputs
