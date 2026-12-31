"""JSONL reader for the entity-consistency dataset."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json
import math


@dataclass(frozen=True)
class Annotation:
    observation_id: str
    video_key: str
    entity_id: str
    frame_key: str
    box: tuple[float, float, float, float] | None
    present: bool


@dataclass(frozen=True)
class Prediction:
    observation_id: str
    video_key: str
    frame_key: str
    cluster_id: str
    box: tuple[float, float, float, float]


def _box(value: Any) -> tuple[float, float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError("box must have four coordinates")
    box = tuple(float(x) for x in value)
    if not all(math.isfinite(x) for x in box) or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
        raise ValueError("box must be a non-empty normalized rectangle")
    return box


def _rows(path: Path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            yield json.loads(line)


def read_annotations(dataset: str | Path) -> list[Annotation]:
    path = Path(dataset)
    if path.is_dir():
        path = path / "observations.jsonl"
    result = []
    seen = set()
    for row in _rows(path):
        oid = str(row["observation_id"])
        if oid in seen:
            raise ValueError(f"duplicate annotation: {oid}")
        seen.add(oid)
        status = row.get("occurrence_status", "present")
        if status not in ("present", "absent") or (status == "absent" and row.get("region_xyxy_norm") is not None):
            raise ValueError(f"Invalid annotation status or box for {oid}")
        present = status == "present"
        result.append(Annotation(
            oid, str(row["video_key"]), str(row.get("ground_truth_id") or row["entity_id"]),
            str(int(row["sample_second"])),
            _box(row["region_xyxy_norm"]) if present else None, present,
        ))
    if not result:
        raise ValueError("empty annotation dataset")
    return result


def read_predictions(path: str | Path) -> list[Prediction]:
    rows = json.loads(Path(path).read_text()) if str(path).endswith(".json") else list(_rows(Path(path)))
    result = []
    seen = set()
    for index, row in enumerate(rows):
        oid = str(row.get("observation_id") or row.get("detection_id") or f"prediction-{index}")
        if oid in seen:
            raise ValueError(f"duplicate prediction: {oid}")
        seen.add(oid)
        frame = row.get("sample_second")
        if frame is None and row.get("timestamp_seconds") is not None:
            timestamp = float(row["timestamp_seconds"])
            if not math.isfinite(timestamp) or timestamp < 0:
                raise ValueError(f"Invalid prediction timestamp {timestamp}")
            frame = math.floor(timestamp)
        if frame is None:
            frame = row.get("frame_key", row.get("frame_index"))
        if frame is None:
            raise ValueError(f"prediction {oid} has no frame key")
        cluster = row.get("cluster_id", row.get("entity_id"))
        if cluster is None or not str(cluster).strip():
            raise ValueError(f"Prediction {oid} has no cluster ID")
        result.append(Prediction(
            oid, str(row["video_key"]), str(int(frame)),
            str(cluster),
            _box(row.get("bbox_xyxy_norm", row.get("bbox_xyxy_normalized"))),
        ))
    return result
