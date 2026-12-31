"""Disk-backed region features from the same vision pass that builds the graph."""

from dataclasses import dataclass
from math import ceil, floor
from pathlib import Path
import json

import numpy as np


@dataclass(frozen=True)
class FeatureRow:
    path: Path
    index: int

    def read(self):
        return np.load(self.path, mmap_mode="r", allow_pickle=False)[self.index]


def save_token_grids(tower, inputs, kwargs, output, directory):
    """Split the packed vision output into one spatial grid per sampled frame."""
    merge = tower.spatial_merge_size
    grid = kwargs["grid_thw"]
    sizes = (grid.prod(-1) // merge**2).tolist()
    tokens = output.pooler_output.split(sizes)
    for index, (values, (t, h, w)) in enumerate(zip(tokens, grid.tolist(), strict=True)):
        if t != 1:
            raise ValueError("Expected a single temporal slice per frame")
        cells = values.reshape(h // merge, w // merge, -1)
        np.save(directory / f"{index}.npy", cells.detach().float().cpu().numpy())


def pool_regions(event, entities, directory, destination):
    """Average all post-merge cells with positive intersection with each box."""
    observations = [o for entity in entities for o in entity.observations]
    if not observations:
        return
    features = None
    for index, frame in enumerate(event.frames):
        cells = np.load(directory / f"{index}.npy", mmap_mode="r", allow_pickle=False)
        h, w, dim = cells.shape
        if features is None:
            features = np.lib.format.open_memmap(
                destination, mode="w+", dtype=np.float32, shape=(len(observations), dim))
        for row, obs in enumerate(observations):
            if obs.frame_id == frame.frame_id:
                x1, y1, x2, y2 = obs.bbox
                region = cells[floor(y1*h):ceil(y2*h), floor(x1*w):ceil(x2*w)]
                features[row] = region.mean(axis=(0, 1))
                obs.appearance = FeatureRow(destination, row)
    features.flush()


def write_index(graph, video):
    with (graph.feature_dir / "index.jsonl").open("w", encoding="utf-8") as index:
        for node in graph.nodes:
            for obs in node["observations"]:
                record = {"video": Path(video).name, "entity_id": node["entity_id"],
                          "node_id": node["node_id"], "frame_id": obs.frame_id,
                          "timestamp": obs.timestamp, "bbox": obs.bbox,
                          "file": obs.appearance.path.name, "row": obs.appearance.index}
                index.write(json.dumps(record, ensure_ascii=False) + "\n")
