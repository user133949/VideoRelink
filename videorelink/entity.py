"""Cross-event identity linking with multimodal history and one-to-one assignment."""

import re
import numpy as np

from .types import EventGraph, GlobalEntity, LocalEntity, Observation, VideoGraph


APPEARANCE_THRESHOLD = 0.75
ATTRIBUTE_THRESHOLD = 0.70
REPRESENTATIVE_OBSERVATIONS = 3


def _cosine(left, right) -> float:
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return float(np.dot(left, right) / denominator) if denominator else -1.0


def _representative(observations: list[Observation], k: int = REPRESENTATIVE_OBSERVATIONS) -> list[Observation]:
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    ordered = sorted(observations, key=lambda item: (
        item.timestamp, item.detection_id or item.observation_id, item.bbox,
    ))
    if len(ordered) <= k:
        return ordered
    if k == 1:
        return ordered[-1:]
    start, end = ordered[0].timestamp, ordered[-1].timestamp
    targets = [start + (end - start) * i / (k + 1) for i in range(1, k + 1)]
    indices: list[int] = []
    for target in targets:
        candidate = min(
            (index for index in range(len(ordered)) if index not in indices),
            key=lambda index: (abs(ordered[index].timestamp - target), index),
        )
        indices.append(candidate)
    indices.sort()
    return [ordered[index] for index in indices]


def _current_features(local: LocalEntity, model):
    regions = _representative(local.observations)
    appearance = np.mean([o.appearance.read() for o in regions], axis=0)
    return appearance, model.embed_text(local.visual_description)


def _candidate(features, existing: GlobalEntity, history_k: int):
    current_appearance, current_attributes = features
    history_observations = _representative(existing.observations, history_k)
    if not history_observations:
        return None
    matches = []
    for observation in history_observations:
        if observation.appearance is None or observation.attributes is None:
            continue
        visual = _cosine(current_appearance, observation.appearance.read())
        attribute = _cosine(current_attributes, observation.attributes)
        if visual >= APPEARANCE_THRESHOLD and attribute >= ATTRIBUTE_THRESHOLD:
            matches.append((visual, attribute, observation))
    # Require a strict majority of the sampled history to support the match.
    required_support = len(history_observations) // 2 + 1
    if len(matches) < required_support:
        return None
    return {"support": len(matches), "required_support": required_support,
            "appearance": float(np.mean([item[0] for item in matches])),
            "attributes": float(np.mean([item[1] for item in matches])),
            "observations": matches}


def merge_event_graphs(graphs: list[EventGraph], model, *, history_k: int = 3) -> VideoGraph:
    """Merge local nodes chronologically with uniform historical sampling.

    The same thresholds apply to every observation count. Candidate matches are
    collected first and then greedily assigned one-to-one, so two entities in a
    single event cannot consume one global identity.
    """
    if type(history_k) is not int or history_k < 1:
        raise ValueError("history_k must be a positive integer")
    graph = VideoGraph()
    next_id = 1
    last_node_by_entity = {}
    for event_graph in sorted(graphs, key=lambda item: item.event.start):
        event = event_graph.event
        graph.frames.update({frame.frame_id: frame for frame in event.frames})
        graph.unresolved_detections.extend(
            {**item, "event_id": event.event_id} for item in event_graph.unresolved_detections
        )
        for local in event_graph.entities:
            local.category = re.sub(r"[^a-z0-9]+", "_", local.category.lower()).strip("_")
            if not local.category:
                raise ValueError("Missing entity category")
        local_features = {local.local_id: _current_features(local, model)
                          for local in event_graph.entities}
        candidates = []
        for local in event_graph.entities:
            for entity_id, existing in graph.entities.items():
                if existing.category != local.category:
                    continue
                match = _candidate(local_features[local.local_id], existing, history_k)
                if match is not None:
                    candidates.append((match["support"], match["appearance"],
                                       match["attributes"], local.local_id, entity_id, match))
        assignments = {}
        used_entities = set()
        for _, _, _, local_id, entity_id, match in sorted(
            candidates,
            key=lambda item: (-item[0], -item[1], -item[2], item[3], item[4]),
        ):
            if local_id not in assignments and entity_id not in used_entities:
                assignments[local_id] = (entity_id, match)
                used_entities.add(entity_id)
        local_to_global = {}
        for local in event_graph.entities:
            _, attributes = local_features[local.local_id]
            if local.local_id in assignments:
                entity_id, match = assignments[local.local_id]
                existing = graph.entities[entity_id]
            else:
                entity_id = f"E{next_id:04d}"
                next_id += 1
                existing = GlobalEntity(entity_id, local.category, local.name)
                graph.entities[entity_id] = existing
                match = None
            for observation in local.observations:
                observation.attributes = attributes
            existing.observations.extend(local.observations)
            existing.visual_description = f"{existing.visual_description} {local.visual_description}".strip()
            existing.attributes.extend(local.attributes)
            existing.evidence_frame_ids = list(dict.fromkeys(
                [*existing.evidence_frame_ids, *local.evidence_frame_ids]
            ))
            node_id = f"{entity_id}@{event.event_id}:{local.local_id}"
            graph.nodes.append({"node_id": node_id, "entity_id": entity_id,
                                "event_id": event.event_id, "local_id": local.local_id,
                                "name": local.name, "category": local.category,
                                "visual_description": local.visual_description,
                                "attributes": list(local.attributes),
                                "evidence_frame_ids": list(local.evidence_frame_ids),
                                "description": local.description,
                                "observations": list(local.observations)})
            if match is not None:
                graph.association_edges.append({
                    "edge_id": f"A{len(graph.association_edges)}",
                    "source_node_id": last_node_by_entity[entity_id],
                    "target_node_id": node_id, "entity_id": entity_id,
                    "support": match["support"],
                    "appearance_similarity": match["appearance"],
                    "attribute_similarity": match["attributes"],
                })
            last_node_by_entity[entity_id] = node_id
            local_to_global[local.local_id] = entity_id
        for relation in event_graph.relations:
            if relation.subject in local_to_global and relation.object in local_to_global:
                graph.relations.append({"event_id": event.event_id,
                                        "edge_id": f"S{len(graph.relations)}",
                                        "source_node_id": last_node_by_entity[local_to_global[relation.subject]],
                                        "target_node_id": last_node_by_entity[local_to_global[relation.object]],
                                        "evidence_timestamps": [graph.frames[f].timestamp
                                                                for f in relation.evidence_frame_ids],
                                        "subject": local_to_global[relation.subject],
                                        "predicate": relation.predicate,
                                        "object": local_to_global[relation.object],
                                        "evidence_frame_ids": list(relation.evidence_frame_ids)})
        graph.events.append({"event_id": event.event_id, "start": event.start,
                             "end": event.end, "summary": event_graph.summary,
                             "entity_ids": sorted(set(local_to_global.values())),
                             "frame_ids": [frame.frame_id for frame in event.frames]})
    return graph
