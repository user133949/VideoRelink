# VideoReLink

VideoReLink is a spatio-temporal graph-based framework for long-video understanding. This repository provides its end-to-end pipeline for semantic-change-aware video analysis, scene-graph construction, historical-state-aware entity linking, query-guided retrieval, evidence assessment, and answer generation.

## Pipeline

```text
video sampling
    -> SSIM/HSV event partitioning
    -> time-based semantic segmentation with LT/CD
    -> object detection and scene-graph extraction
    -> cross-event entity linking
    -> graph and visual retrieval
    -> evidence assessment and answer generation
```

Event segmentation is independent of detection, so the pipeline segments events before running detection. Entity linking uses an appearance threshold of `0.75`, an attribute-consistency threshold of `0.70`, and majority support from the sampled historical observations.

## Models

The default model root is the project-local `models` directory. Set `VIDEORELINK_MODEL_ROOT` to use another root. The default roles are as follows.

- `Qwen3.5-9B` for scene-graph extraction and region features
- `Qwen3-VL-Embedding-2B` for semantic change detection and semantic matching
- `Qwen3.5-35B-A3B` for retrieval planning, retrieval, and answer generation
- An explicitly supplied YOLO checkpoint for object detection

Model loading defaults to local files, `bfloat16`, and `device_map="auto"`. These are constructor defaults and can be overridden when calling the model classes.

## Retrieval operators

| Operator | Function |
| --- | --- |
| `SEARCH` | Rank nodes by the semantic similarity of their descriptions to the query |
| `RELATE` | Traverse semantic relations |
| `TEMPORAL` | Retrieve time-local and cross-event evidence |
| `INTERSECT` | Combine multiple constraints |
| `GLOBAL` | Select representative evidence across the video |
| `VISUAL` | Retrieve semantically matching video segments |

Feedback retrieval runs for at most 10 rounds by default. The planner and segment retriever use the question stem. The assessor sees all answer choices and can request additional context before reassessing the evidence. The generator receives the complete question and all accumulated evidence.

Entity linking uses `K=3` historical representatives by default and accepts `--history-k 1`, `2`, `3`, or `5` for the corresponding sensitivity settings.

## Run

Use Python 3.11 and install the dependencies with `python -m pip install -r requirements.txt`. Supply the video, YOLO11s checkpoint, and local Qwen weights.

```bash
python pipeline.py /path/to/video.mp4 \
  "What did the person do immediately before sitting down?
A. Opened a window
B. Put a bag on the floor
C. Picked up a book
D. Turned off the lights" \
  --detector-model /path/to/yolo11s.pt \
  --max-rounds 10 \
  --history-k 3
```

The scene graph and region features share a single vision pass. The graph references rows in disk-backed NumPy arrays. By default the files live in a temporary directory under the working directory for the lifetime of the graph. Use `--feature-dir /path/to/features` to keep a separate subdirectory per run with an `index.jsonl` mapping each region to its file and row.

## Experiments

`Experiment/SemanticChangeDetection` includes segment annotations and evaluates semantic changes using LT and CD.

`Experiment/EntityConsistency` contains the entity annotations, detector-box alignment, and target-specific pairwise precision, recall, and F1 averaged across videos.

Run the experiments from the project root. The datasets include annotations. Supply the original LVBench videos separately as `<video_key>.mp4`.

```bash
python -m Experiment.SemanticChangeDetection.evaluate \
  --source-root /path/to/videos --model models/Qwen3-VL-Embedding-2B
python -m Experiment.EntityConsistency.evaluate \
  --source-root /path/to/videos --detector-model /path/to/yolo11s.pt --history-k 3
```

To evaluate another system, pass `--predictions predictions.jsonl` in place of `--source-root`. Each line describes a person detection with `video_key`, `sample_second`, `cluster_id`, and normalized `bbox_xyxy_norm` coordinates.
