"""Data objects passed between pipeline stages."""

from dataclasses import dataclass, field
from typing import Any
from pathlib import Path
from tempfile import TemporaryDirectory

from .regions import FeatureRow


@dataclass
class Frame:
    frame_id: str
    timestamp: float
    image: Any


@dataclass
class Event:
    event_id: str
    start: float
    end: float
    frames: list[Frame]
    semantic_feature: Any | None = None
    visual_segments: list["Event"] = field(default_factory=list)
    anchor_id: str | None = None


@dataclass
class Detection:
    detection_id: str
    frame_id: str
    timestamp: float
    label: str
    bbox: tuple[float, float, float, float]
    score: float


@dataclass
class Observation:
    detection_id: str | None
    frame_id: str
    timestamp: float
    bbox: tuple[float, float, float, float] | None
    appearance: FeatureRow | None = None
    attributes: Any | None = None
    observation_source: str = "detector"
    source_detection_ids: list[str] = field(default_factory=list)
    observation_id: str = ""


@dataclass
class LocalEntity:
    local_id: str
    name: str
    category: str
    description: str
    observations: list[Observation] = field(default_factory=list)
    visual_description: str = ""
    attributes: list[dict[str, Any]] = field(default_factory=list)
    evidence_frame_ids: list[str] = field(default_factory=list)


@dataclass
class Relation:
    subject: str
    predicate: str
    object: str
    evidence_frame_ids: list[str] = field(default_factory=list)


@dataclass
class EventGraph:
    event: Event
    entities: list[LocalEntity]
    relations: list[Relation]
    summary: str
    unresolved_detections: list[dict[str, str]] = field(default_factory=list)


@dataclass
class GlobalEntity:
    entity_id: str
    category: str
    name: str
    observations: list[Observation] = field(default_factory=list)
    visual_description: str = ""
    attributes: list[dict[str, Any]] = field(default_factory=list)
    evidence_frame_ids: list[str] = field(default_factory=list)


@dataclass
class VideoGraph:
    entities: dict[str, GlobalEntity] = field(default_factory=dict)
    relations: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    frames: dict[str, Frame] = field(default_factory=dict)
    nodes: list[dict[str, Any]] = field(default_factory=list)
    association_edges: list[dict[str, Any]] = field(default_factory=list)
    unresolved_detections: list[dict[str, Any]] = field(default_factory=list)
    visual_segments: list[Event] = field(default_factory=list)
    feature_dir: Path | None = None
    temporary_features: TemporaryDirectory | None = field(default=None, repr=False)

