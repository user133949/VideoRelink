"""Compute LT/CD scores, AUROC with bootstrap confidence intervals, and threshold metrics."""

from pathlib import Path
from typing import Any
import argparse
import json
import numpy as np

if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Experiment.SemanticChangeDetection.encode import encode_row, read_labels
from videorelink.model import QwenVL2B


def measure(history: np.ndarray, current: np.ndarray) -> tuple[float, float, int]:
    history = np.asarray(history, dtype=np.float64)
    current = np.asarray(current, dtype=np.float64)
    history_norms = np.linalg.norm(history, axis=1, keepdims=True)
    current_norm = float(np.linalg.norm(current))
    if (not np.all(np.isfinite(history_norms)) or np.any(history_norms == 0.0) or
            not np.isfinite(current_norm) or current_norm == 0.0):
        raise ValueError("semantic embeddings must be finite and non-zero")
    history = history / history_norms
    current = current / current_norm
    cosine = float(current @ history[-1])
    _, singular, basis = np.linalg.svd(history, full_matrices=False)
    keep = singular > np.finfo(float).eps * max(history.shape) * singular[0]
    orthogonal = basis[keep]
    residual = current - (current @ orthogonal.T) @ orthogonal
    return cosine, float(np.linalg.norm(residual)), int(keep.sum())


def classify(cosine: float, residual: float) -> tuple[bool, bool, bool]:
    lt = cosine < 0.80
    cd = residual > 0.50
    return lt, cd, lt or cd


def binary_metrics(predictions: list[bool], labels: list[int]) -> dict[str, float]:
    tp = sum(pred and label for pred, label in zip(predictions, labels))
    fp = sum(pred and not label for pred, label in zip(predictions, labels))
    fn = sum(not pred and label for pred, label in zip(predictions, labels))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall)
            if precision + recall else 0.0}


def bootstrap(rows, repetitions=2000, seed=20261222):
    """Resample source videos jointly across labels and history lengths."""
    keys, index = np.unique([row["key"] for row in rows], return_inverse=True)
    samples = np.random.default_rng(seed).integers(len(keys), size=(repetitions, len(keys)))
    counts = np.array([np.bincount(sample, minlength=len(keys)) for sample in samples])
    return counts[:, index].astype(float)


def auroc_ci(values, labels, weights):
    positive = labels.astype(bool)
    differences = values[positive, None] - values[None, ~positive]
    wins = (differences > 0).astype(float) + 0.5 * (differences == 0)
    wp, wn = weights[:, positive], weights[:, ~positive]
    denom = wp.sum(axis=1) * wn.sum(axis=1)
    valid = denom > 0
    if not valid.any():
        raise ValueError("AUROC requires positive and negative samples")
    samples = ((wp @ wins) * wn).sum(axis=1)[valid] / denom[valid]
    low, high = np.percentile(samples, [2.5, 97.5])
    return {"auroc": float(wins.mean()), "ci_low": float(low), "ci_high": float(high)}


def evaluate(rows: list[dict[str, Any]], vectors: dict[str, np.ndarray]) -> dict[str, Any]:
    labels = np.asarray([int(row["label"]) for row in rows])
    weights = bootstrap(rows)
    scores_by_parts = {parts: {"LT": [], "CD": []} for parts in (2, 3, 4)}
    predictions_by_parts = {parts: {name: [] for name in ("LT", "CD", "LT + CD")}
                            for parts in (2, 3, 4)}
    scores = []
    for row in rows:
        vector = vectors[row["sample_id"]]
        cursor = 0
        for parts in (2, 3, 4):
            history = vector[cursor:cursor + parts]
            cursor += parts
            cosine, residual, rank = measure(history, vector[-1])
            lt, cd, union = classify(cosine, residual)
            scores_by_parts[parts]["LT"].append(1 - cosine)
            scores_by_parts[parts]["CD"].append(residual)
            predictions_by_parts[parts]["LT"].append(lt)
            predictions_by_parts[parts]["CD"].append(cd)
            predictions_by_parts[parts]["LT + CD"].append(union)
            scores.append({"sample_id": row["sample_id"], "parts": parts,
                           "cosine": cosine, "LT": 1 - cosine,
                           "CD": residual, "rank": rank})
    result = {"n": len(rows), "scores": scores, "by_history_segments": {}}
    for parts in (2, 3, 4):
        result["by_history_segments"][str(parts)] = {
            "auroc": {name: auroc_ci(np.asarray(values), labels, weights)
                      for name, values in scores_by_parts[parts].items()},
            "metrics": {name: binary_metrics(predictions, labels.tolist())
                        for name, predictions in predictions_by_parts[parts].items()},
        }
    settings = result["by_history_segments"].values()
    result["averages"] = {
        method: {metric: sum(s["metrics"][method][metric] for s in settings) / len(settings)
                 for metric in ("precision", "recall", "f1")}
        for method in ("LT", "CD", "LT + CD")
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, default=Path(__file__).parent / "dataset/labels.jsonl")
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    rows = read_labels(args.labels)
    embedder = QwenVL2B(args.model)
    vectors = {row["sample_id"]: encode_row(row, args.source_root, embedder) for row in rows}
    print(json.dumps(evaluate(rows, vectors), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
