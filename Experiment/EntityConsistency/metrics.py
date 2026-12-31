"""Box alignment and pairwise identity precision/recall."""

from collections import Counter, defaultdict
from math import comb
from typing import Iterable

try:
    from .data import Annotation, Prediction
except ImportError:  # direct ``python evaluate.py`` execution
    from data import Annotation, Prediction


def iou(left, right) -> float:
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_left = (left[2] - left[0]) * (left[3] - left[1])
    area_right = (right[2] - right[0]) * (right[3] - right[1])
    return intersection / (area_left + area_right - intersection) if intersection else 0.0


def align_boxes(annotations: list[Annotation], predictions: list[Prediction], threshold: float = 0.30):
    """Greedily make one-to-one matches within a video frame."""
    if not 0 <= threshold <= 1:
        raise ValueError("IoU threshold must be in [0, 1]")
    candidates = sorted(
        ((iou(annotation.box, prediction.box), ai, pi)
         for ai, annotation in enumerate(annotations) if annotation.box is not None
         for pi, prediction in enumerate(predictions)), key=lambda item: -item[0],
    )
    matched_a, matched_p, matches = set(), set(), {}
    for score, ai, pi in candidates:
        if score <= 0 or score < threshold or ai in matched_a or pi in matched_p:
            continue
        matched_a.add(ai)
        matched_p.add(pi)
        matches[ai] = pi
    return matches


def score_question(annotations: list[Annotation], predictions: list[Prediction], iou_threshold: float = 0.30):
    if len({(item.video_key, item.entity_id) for item in annotations}) != 1:
        raise ValueError("score_question expects one annotated target")
    reviewed = {item.frame_key for item in annotations}
    if len(reviewed) != len(annotations):
        raise ValueError("Expected one target annotation per reviewed second")
    present = [item for item in annotations if item.present]
    pred = [p for p in predictions if p.video_key == annotations[0].video_key
            and p.frame_key in reviewed]
    by_frame = defaultdict(list)
    for index, prediction in enumerate(pred):
        by_frame[prediction.frame_key].append(index)
    bound = set()
    for item in present:
        indices = by_frame[item.frame_key]
        matches = align_boxes([item], [pred[j] for j in indices], iou_threshold)
        if 0 in matches:
            bound.add(indices[matches[0]])
    target = Counter(pred[j].cluster_id for j in bound)
    extra = Counter(p.cluster_id for j, p in enumerate(pred) if j not in bound)
    true_pairs = sum(comb(count, 2) for count in target.values())
    false_positive = sum(count * extra[cluster] for cluster, count in target.items())
    false_negative = comb(len(present), 2) - true_pairs
    matched = len(bound)
    precision = true_pairs / (true_pairs + false_positive) if true_pairs + false_positive else 0.0
    recall = true_pairs / (true_pairs + false_negative) if true_pairs + false_negative else 0.0
    return {"tp": true_pairs, "fp": false_positive, "fn": false_negative,
            "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "matched": matched, "ground_truth": len(present)}


def evaluate_video(video_key: str, annotations: Iterable[Annotation], predictions: Iterable[Prediction], iou_threshold: float = 0.30):
    ground_truth = [item for item in annotations if item.video_key == video_key]
    predicted = [item for item in predictions if item.video_key == video_key]
    by_entity = defaultdict(list)
    for item in ground_truth:
        by_entity[item.entity_id].append(item)
    totals = {"tp": 0, "fp": 0, "fn": 0, "matched": 0, "ground_truth": 0}
    for entity_annotations in by_entity.values():
        reviewed_frames = {item.frame_key for item in entity_annotations}
        result = score_question(entity_annotations,
                                [item for item in predicted if item.frame_key in reviewed_frames],
                                iou_threshold)
        for key in totals:
            totals[key] += result[key]
    precision = totals["tp"] / (totals["tp"] + totals["fp"]) if totals["tp"] + totals["fp"] else 0.0
    recall = totals["tp"] / (totals["tp"] + totals["fn"]) if totals["tp"] + totals["fn"] else 0.0
    return {**totals, "video_key": video_key, "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}
