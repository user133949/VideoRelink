"""Evaluate a prediction JSONL file against the entity dataset."""

import argparse
from collections import Counter
import json
from pathlib import Path

if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Experiment.EntityConsistency.data import read_annotations, read_predictions
from Experiment.EntityConsistency.metrics import evaluate_video


def evaluate(dataset, predictions=None, iou_threshold=0.30, *, source_root=None,
             detector_model="yolo11s.pt", history_k=3, feature_dir=None):
    annotations = read_annotations(dataset)
    videos = sorted({item.video_key for item in annotations})
    if predictions is not None:
        predicted = read_predictions(predictions)
        per_video = [evaluate_video(video, annotations, predicted, iou_threshold) for video in videos]
    else:
        from videorelink.model import Qwen9B, QwenVL2B
        from videorelink.pipeline import build_video_graph
        from Experiment.EntityConsistency.alignment import graph_predictions

        semantic, scene = QwenVL2B(), Qwen9B()
        per_video = []
        for video in videos:
            graph = build_video_graph(Path(source_root) / f"{video}.mp4", semantic, scene,
                                      detector_model, history_k=history_k, feature_dir=feature_dir,
                                      sample_at_start=True)
            reviewed = {a.frame_key for a in annotations if a.video_key == video}
            counts = Counter(str(int(frame.timestamp)) for frame in graph.frames.values())
            invalid = sorted(key for key in reviewed if counts[key] != 1)
            if invalid:
                raise ValueError(f"{video}: expected one sampled frame per reviewed second {invalid}")
            predicted = graph_predictions(graph, video, detector_model)
            per_video.append(evaluate_video(video, annotations, predicted, iou_threshold))
            del graph
    totals = {key: sum(row[key] for row in per_video) for key in ("tp", "fp", "fn", "matched", "ground_truth")}
    precision = totals["tp"] / (totals["tp"] + totals["fp"]) if totals["tp"] + totals["fp"] else 0.0
    recall = totals["tp"] / (totals["tp"] + totals["fn"]) if totals["tp"] + totals["fn"] else 0.0
    return {"micro": {**totals, "precision": precision, "recall": recall,
                      "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0},
            "macro": {"videos": len(videos),
                      "precision": sum(row["precision"] for row in per_video) / len(per_video),
                      "recall": sum(row["recall"] for row in per_video) / len(per_video),
                      "f1": sum(row["f1"] for row in per_video) / len(per_video)},
            "per_video": per_video}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path(__file__).parent / "dataset")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--predictions", type=Path)
    inputs.add_argument("--source-root", type=Path)
    parser.add_argument("--detector-model", default="yolo11s.pt")
    parser.add_argument("--feature-dir", type=Path)
    parser.add_argument("--history-k", type=int, default=3)
    parser.add_argument("--iou-threshold", type=float, default=0.30)
    args = parser.parse_args()
    print(json.dumps(evaluate(**vars(args)), ensure_ascii=False, indent=2))
