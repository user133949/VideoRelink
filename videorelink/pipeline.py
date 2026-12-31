"""VideoReLink pipeline."""

from pathlib import Path
from typing import Any
from tempfile import TemporaryDirectory, mkdtemp

from .detection import detect_events
from .entity import merge_event_graphs
from .events import partition_events, segment_events
from .generation import generate_answer
from .model import (RETRIEVAL_GENERATION_MODEL_PATH, Qwen35, Qwen9B,
                    QwenVL2B)
from .regions import write_index
from .retrieval import retrieve_with_feedback
from .sampling import sample_video
from .scene_graph import build_event_graph


def build_video_graph(video, semantic, scene_model, detector_model, *, sample_fps=1.0, history_k=3,
                      feature_dir=None, sample_at_start=False):
    frames, duration = sample_video(video, fps=sample_fps, sample_at_start=sample_at_start)
    event_units = partition_events(frames, duration=duration)
    events = segment_events(event_units, semantic)
    detections = detect_events(events, detector_model)
    temporary = None
    if feature_dir is None:
        temporary = TemporaryDirectory(prefix="regions-", dir=Path.cwd())
        directory = Path(temporary.name)
    else:
        Path(feature_dir).mkdir(parents=True, exist_ok=True)
        directory = Path(mkdtemp(prefix="regions-", dir=feature_dir)).resolve()
    event_graphs = [build_event_graph(event, boxes, scene_model, directory)
                    for event, boxes in zip(events, detections)]
    graph = merge_event_graphs(event_graphs, semantic, history_k=history_k)
    graph.feature_dir = directory
    graph.temporary_features = temporary
    if feature_dir is not None:
        write_index(graph, video)
    graph.visual_segments = [segment for event in event_units for segment in event.visual_segments]
    # A skipped segment extends coverage without creating a new observation.
    windows = {window["event_id"]: window for window in graph.events}
    for segment in graph.visual_segments:
        window = windows[segment.anchor_id]
        window["coverage_interval"] = [window["start"], segment.end]
        window.setdefault("coverage_frame_ids", []).extend(f.frame_id for f in segment.frames)
    for item in graph.nodes + graph.relations:
        item["coverage_interval"] = windows[item["event_id"]]["coverage_interval"]
    graph.frames.update({frame.frame_id: frame for frame in frames})
    return graph


def run_pipeline(video: str | Path, question: str, *, detector_model: str | Path = "yolo11s.pt",
                 sample_fps: float = 1.0,
                 retriever_generator_model: str | Path = RETRIEVAL_GENERATION_MODEL_PATH,
                 scene_graph_model: str | Path | None = None,
                 semantic_model: str | Path | None = None,
                 max_rounds: int = 10, history_k: int = 3,
                 feature_dir: str | Path | None = None) -> dict[str, Any]:
    semantic = QwenVL2B(semantic_model) if semantic_model else QwenVL2B()
    scene_model = Qwen9B(scene_graph_model) if scene_graph_model else Qwen9B()
    graph = build_video_graph(video, semantic, scene_model, detector_model,
                              sample_fps=sample_fps, history_k=history_k, feature_dir=feature_dir)
    del scene_model
    retriever_generator = Qwen35(retriever_generator_model)
    evidence = retrieve_with_feedback(
        question, graph, retriever_generator, semantic, max_rounds=max_rounds
    )
    answer = generate_answer(question, graph, evidence, retriever_generator)
    return {"answer": answer, "plan": evidence["rounds"], "evidence": evidence, "graph": graph}
