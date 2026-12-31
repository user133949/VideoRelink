"""Build an event scene graph and bind model entities to real observations."""

import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from .model import Qwen9B
from .prompts import render
from .regions import pool_regions
from .types import Detection, Event, EventGraph, LocalEntity, Observation, Relation


def scene_schema():
    text = {"type": "string"}
    ids = {"type": "array", "items": text}

    def record(**fields):
        return {"type": "object", "additionalProperties": False,
                "properties": fields, "required": list(fields)}

    def records(**fields):
        return {"type": "array", "items": record(**fields)}

    box = {"type": "array", "minItems": 4, "maxItems": 4,
           "items": {"type": "number", "minimum": 0, "maximum": 1}}
    entities = records(
        local_entity_id=text, name=text, category=text,
        visual_description={"type": "string", "description":
                            "Self-contained physical appearance description for visual "
                            "identity matching: clothing, body/shape, color, texture, "
                            "markings, face, hair, and accessories."},
        description={"type": "string", "description":
                     "General video-understanding description of this entity's role, "
                     "actions, interactions, posture, state, context, and appearance."},
        attributes=records(name=text, value=text, evidence_frame_ids=ids),
        detection_ids=ids, evidence_frame_ids=ids,
        visual_regions=records(frame_id=text, bbox_xyxy_normalized=box),
    )
    return record(scene_summary=text, entities=entities,
                  relations=records(subject_entity_id=text, predicate=text, object_entity_id=text,
                                    evidence_frame_ids=ids),
                  unresolved_detections=records(detection_id=text, reason=text))


def _scene_prompt(event: Event, detections: list[Detection]) -> str:
    order = [{"image_number": index, "frame_id": frame.frame_id,
              "timestamp_seconds": frame.timestamp}
             for index, frame in enumerate(event.frames, 1)]
    inventory = {item["frame_id"]: {**item, "detections": []} for item in order}
    if len(inventory) != len(order) or not order:
        raise ValueError("An event needs distinct frame IDs")
    if len({d.detection_id for d in detections}) != len(detections):
        raise ValueError("Duplicate detection ID")
    for detection in detections:
        if detection.frame_id not in inventory:
            raise ValueError("Detection outside the current event")
        entry = inventory[detection.frame_id]
        entry["detections"].append({
            "detection_id": detection.detection_id, "class_name": detection.label,
            "bbox_xyxy_normalized": [round(x, 6) for x in detection.bbox],
        })
    context = {"window_id": event.event_id, "start_seconds": event.start,
               "end_seconds": event.end, "frame_order": order}
    return render("window_scene_graph.md", WINDOW_CONTEXT=context,
                  DETECTION_CONTEXT=list(inventory.values()),
                  OUTPUT_SCHEMA=json.dumps(scene_schema(), indent=2))


def build_event_graph(event: Event, detections: list[Detection], model: Qwen9B,
                      feature_dir: Path) -> EventGraph:
    prompt = _scene_prompt(event, detections)
    with TemporaryDirectory(dir=feature_dir) as temp:
        grids = Path(temp)
        payload = model.generate_scene(prompt, event.frames, grids)
        graph = parse_scene(event, detections, payload)
        pool_regions(event, graph.entities, grids, feature_dir / f"{event.event_id}.npy")
    return graph


def parse_scene(event: Event, detections: list[Detection], payload: dict) -> EventGraph:
    by_id = {item.detection_id: item for item in detections}
    frame_ids = {frame.frame_id for frame in event.frames}
    if not isinstance(payload, dict):
        raise ValueError("scene graph response must be an object")
    if set(payload) != {"scene_summary", "entities", "relations", "unresolved_detections"}:
        raise ValueError("scene graph response has invalid root fields")
    if not isinstance(payload["scene_summary"], str) or not payload["scene_summary"].strip():
        raise ValueError("scene_summary must be non-empty text")
    if not all(isinstance(payload.get(key), list) for key in ("entities", "relations", "unresolved_detections")):
        raise ValueError("scene graph response is missing required arrays")
    entities: list[LocalEntity] = []
    assigned_detection_ids: set[str] = set()
    local_ids: set[str] = set()
    for raw in payload["entities"]:
        if not isinstance(raw, dict):
            raise ValueError("entity entry must be an object")
        required_entity_fields = {
            "local_entity_id", "name", "category", "visual_description",
            "description", "attributes", "detection_ids", "evidence_frame_ids",
        }
        if required_entity_fields - set(raw) or set(raw) - required_entity_fields - {"visual_regions"}:
            raise ValueError("entity entry is missing required fields")
        local_id = raw["local_entity_id"]
        if (not isinstance(local_id, str) or
                not re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", local_id) or
                local_id in local_ids):
            raise ValueError("local_entity_id must be unique lower snake case")
        local_ids.add(local_id)
        for field in ("name", "category", "visual_description", "description"):
            if not isinstance(raw[field], str) or not raw[field].strip():
                raise ValueError(f"entity {field} must be non-empty text")
        detection_ids = raw.get("detection_ids", [])
        if not isinstance(detection_ids, list) or not all(isinstance(d, str) for d in detection_ids):
            raise ValueError("detection_ids must be an array")
        detection_ids = list(dict.fromkeys(detection_ids))
        regions = raw.get("visual_regions", [])
        if not isinstance(regions, list):
            raise ValueError("visual_regions must be an array")
        parsed_regions: list[tuple[str, tuple[float, float, float, float]]] = []
        for region in regions:
            if not isinstance(region, dict):
                raise ValueError("visual region must be an object")
            if set(region) != {"frame_id", "bbox_xyxy_normalized"}:
                raise ValueError("Invalid visual region fields")
            frame_id = region["frame_id"]
            if frame_id not in frame_ids:
                raise ValueError("Region outside the current segment")
            values = region["bbox_xyxy_normalized"]
            if not isinstance(values, list) or any(type(x) not in (float, int) for x in values):
                raise ValueError("Invalid visual region coordinates")
            bbox = tuple(values)
            if len(bbox) != 4 or not (0 <= bbox[0] < bbox[2] <= 1 and 0 <= bbox[1] < bbox[3] <= 1):
                raise ValueError("visual region must be a non-empty normalized box")
            if (frame_id, bbox) not in parsed_regions:
                parsed_regions.append((frame_id, bbox))
        corrected_frames = {frame_id for frame_id, _ in parsed_regions}
        observations: list[Observation] = []
        for detection_id in detection_ids:
            if detection_id not in by_id:
                raise ValueError(f"unknown detection reference: {detection_id}")
            if detection_id in assigned_detection_ids:
                raise ValueError(f"detection is assigned to multiple entities: {detection_id}")
            assigned_detection_ids.add(detection_id)
            detection = by_id[detection_id]
            if detection.frame_id in corrected_frames:
                continue
            observations.append(Observation(
                detection_id=detection.detection_id, frame_id=detection.frame_id,
                timestamp=detection.timestamp, bbox=detection.bbox,
                observation_id=detection.detection_id,
                source_detection_ids=[detection_id],
            ))
        for frame_id, bbox in parsed_regions:
            frame = next(item for item in event.frames if item.frame_id == frame_id)
            source_ids = [item for item in detection_ids if by_id[item].frame_id == frame_id]
            identity = [event.event_id, local_id, frame_id, bbox]
            region_id = "vlm_region:" + hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:24]
            observations.append(Observation(
                None, frame_id, frame.timestamp, bbox,
                observation_id=region_id,
                observation_source="vlm_region", source_detection_ids=source_ids,
            ))
        if not observations:
            raise ValueError(f"entity {local_id} has no grounded observation")
        evidence_frame_ids = raw.get("evidence_frame_ids", [])
        if (not isinstance(evidence_frame_ids, list) or
                any(not isinstance(frame_id, str) or frame_id not in frame_ids
                    for frame_id in evidence_frame_ids)):
            raise ValueError("entity evidence_frame_ids must be non-empty event frame IDs")
        evidence_frame_ids = list(dict.fromkeys(
            [*evidence_frame_ids, *(obs.frame_id for obs in observations)]))
        attributes = raw.get("attributes", [])
        if not isinstance(attributes, list):
            raise ValueError("entity attributes must be an array")
        for attribute in attributes:
            if (not isinstance(attribute, dict) or
                    set(attribute) != {"name", "value", "evidence_frame_ids"} or
                    not isinstance(attribute.get("name"), str) or
                    not isinstance(attribute.get("value"), str) or
                    not attribute["name"].strip() or not attribute["value"].strip()):
                raise ValueError("each attribute must contain name and value")
            attribute_frames = attribute.get("evidence_frame_ids", [])
            if not isinstance(attribute_frames, list) or not attribute_frames or any(frame_id not in frame_ids for frame_id in attribute_frames):
                raise ValueError("attribute evidence_frame_ids must refer to event frames")
        entities.append(LocalEntity(
            local_id=local_id, name=raw["name"], category=raw["category"],
            description=raw["description"], observations=observations,
            visual_description=str(raw.get("visual_description", "")),
            attributes=attributes, evidence_frame_ids=evidence_frame_ids,
        ))
    relations = []
    for raw in payload["relations"]:
        if (not isinstance(raw, dict) or
                set(raw) != {"subject_entity_id", "predicate", "object_entity_id", "evidence_frame_ids"}):
            raise ValueError("relation entry has invalid fields")
        subject = raw.get("subject_entity_id")
        object_id = raw.get("object_entity_id")
        evidence = raw.get("evidence_frame_ids", [])
        if (subject not in local_ids or object_id not in local_ids or
                subject == object_id or not isinstance(raw.get("predicate"), str) or
                not re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", raw["predicate"])):
            raise ValueError("relation references an unknown local entity")
        if (not isinstance(evidence, list) or not evidence or
                any(frame_id not in frame_ids for frame_id in evidence)):
            raise ValueError("relation evidence_frame_ids must be non-empty event frame IDs")
        relations.append(Relation(str(subject), str(raw["predicate"]), str(object_id),
                                  list(dict.fromkeys(evidence))))
    unresolved = []
    unresolved_ids: set[str] = set()
    for raw in payload["unresolved_detections"]:
        if (not isinstance(raw, dict) or set(raw) != {"detection_id", "reason"} or
                raw.get("detection_id") not in by_id or
                not isinstance(raw.get("reason"), str) or not raw["reason"].strip()):
            raise ValueError("unresolved_detections contains an unknown detection")
        detection_id = str(raw["detection_id"])
        if detection_id in assigned_detection_ids or detection_id in unresolved_ids:
            raise ValueError(f"detection is assigned more than once: {detection_id}")
        unresolved_ids.add(detection_id)
        unresolved.append({"detection_id": detection_id,
                           "reason": str(raw.get("reason", ""))})
    if assigned_detection_ids | unresolved_ids != set(by_id):
        missing = sorted(set(by_id) - assigned_detection_ids - unresolved_ids)
        raise ValueError(f"detections missing from scene graph: {missing}")
    return EventGraph(event, entities, relations, str(payload.get("scene_summary", "")), unresolved)
