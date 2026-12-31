"""Align person identities to detections on frames without a new scene graph."""

from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from videorelink.detection import detect_events
from .data import Prediction
from .metrics import iou


def bind_people(anchors, detections, threshold=0.05):
    if not anchors or not detections:
        return
    by_entity = defaultdict(list)
    for entity, box in anchors:
        by_entity[entity].append(box)
    entities = list(by_entity)
    weights = np.array([[max(iou(box, d.bbox) for box in by_entity[entity]) for d in detections]
                        for entity in entities])
    weights[weights < threshold] = 0
    rows, columns = linear_sum_assignment(weights, maximize=True)
    for i, j in zip(rows, columns):
        if weights[i, j] > 0:
            yield entities[i], detections[j]


def graph_predictions(graph, video, detector_model):
    anchors = defaultdict(list)
    for node in graph.nodes:
        if node["category"] != "person":
            continue
        observations = node["observations"]
        for index, obs in enumerate(observations):
            yield Prediction(f"{video}/{node['node_id']}/{index}", video, str(int(obs.timestamp)),
                             node["entity_id"], obs.bbox)
        last = max(obs.timestamp for obs in observations)
        anchors[node["event_id"]].extend((node["entity_id"], obs.bbox)
                                         for obs in observations if obs.timestamp == last)

    full = {event["event_id"] for event in graph.events}
    skipped = [segment for segment in graph.visual_segments if segment.event_id not in full]
    if not skipped:
        return
    boxes = iter(detect_events(skipped, detector_model))
    for segment in graph.visual_segments:
        if segment.event_id in full:
            continue
        by_frame = defaultdict(list)
        for detection in next(boxes):
            if detection.label == "person":
                by_frame[detection.frame_id].append(detection)
        for detections in by_frame.values():
            for entity, detection in bind_people(anchors[segment.anchor_id], detections):
                yield Prediction(f"{video}/{detection.detection_id}", video,
                                 str(int(detection.timestamp)), entity, detection.bbox)
