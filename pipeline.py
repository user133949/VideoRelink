"""Command-line entry point for the VideoReLink pipeline."""

from pathlib import Path
import argparse

from videorelink.pipeline import run_pipeline

__all__ = ["run_pipeline"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("question")
    parser.add_argument("--detector-model", default="yolo11s.pt")
    parser.add_argument("--fps", type=float, default=1.0)
    parser.add_argument("--max-rounds", type=int, default=10)
    parser.add_argument("--feature-dir", type=Path)
    parser.add_argument("--history-k", type=int, default=3,
                        help="number of representative observations used for entity matching")
    args = parser.parse_args()
    result = run_pipeline(
        args.video, args.question, detector_model=args.detector_model,
        sample_fps=args.fps, max_rounds=args.max_rounds, history_k=args.history_k, feature_dir=args.feature_dir,
    )
    if result["evidence"]["termination"] == "no_evidence":
        raise SystemExit("Retrieval returned no evidence.")
    print(result["answer"])

