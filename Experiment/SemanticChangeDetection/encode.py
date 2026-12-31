"""Read labeled intervals and encode their temporal groups."""

from pathlib import Path
from typing import Any
import numpy as np

from videorelink.events import _unit


GROUPS = [(start, start + 12 // parts) for parts in (2, 3, 4)
          for start in range(0, 12, 12 // parts)] + [(12, 16)]


def read_labels(path: str | Path) -> list[dict[str, Any]]:
    import json
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("labels must contain unique sample_id values")
    if any(row["label"] not in (0, 1) for row in rows):
        raise ValueError("labels must be binary")
    return rows


def read_interval(video, row):
    import av

    frames = []
    with av.open(str(video)) as source:
        stream = source.streams.video[0]
        start = row["start_s"]
        source.seek(int(start / stream.time_base), stream=stream)
        for frame in source.decode(stream):
            target = start + len(frames)
            if frame.time < target - 1e-8:
                continue
            if (frame.time >= target + 0.09 or frame.time >= row["end_s"] or
                    (frame.time < row["split_s"] - 1e-8) != (len(frames) < 12)):
                raise ValueError(f"Frame outside the annotated interval in {video}")
            frames.append(frame.to_ndarray(format="bgr24"))
            if len(frames) == 16:
                break
    if len(frames) != 16:
        raise ValueError(f"Incomplete interval in {video}")
    return frames


def encode_row(row: dict[str, Any], source_root: str | Path, embedder) -> np.ndarray:
    frames = read_interval(Path(source_root) / f"{row['key']}.mp4", row)
    return np.stack([_unit(embedder.embed_images_joint(frames[start:end]))
                     for start, end in GROUPS])
