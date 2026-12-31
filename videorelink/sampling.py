"""Sample one frame per interval at its start or nearest its center."""

from pathlib import Path
import math

import av

from .types import Frame


def sample_video(video: str | Path, *, fps: float = 1.0,
                 sample_at_start: bool = False) -> tuple[list[Frame], float]:
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive")
    frames = []
    with av.open(str(video)) as source:
        stream = source.streams.video[0]
        if stream.duration is None and source.duration is None:
            raise ValueError("Video duration is unavailable")
        duration = (float(stream.duration * stream.time_base) if stream.duration is not None
                    else source.duration / av.time_base)
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("Invalid video duration")
        origin, previous = None, -1.0
        slot, best, distance = 0, None, math.inf
        for index, frame in enumerate(source.decode(stream)):
            if frame.pts is None:
                raise ValueError(f"Missing timestamp at frame {index}")
            if origin is None:
                origin = frame.pts
            timestamp = float((frame.pts - origin) * stream.time_base)
            if timestamp <= previous:
                raise ValueError(f"Non-increasing timestamp at frame {index}")
            previous = timestamp
            current = int(timestamp * fps)
            if current != slot:
                if best is not None:
                    frames.append(_sample(*best))
                slot, best, distance = current, None, math.inf
            target = slot / fps if sample_at_start else (slot / fps + min(duration, (slot + 1) / fps)) / 2
            if abs(timestamp - target) < distance:
                best, distance = (index, timestamp, frame), abs(timestamp - target)
        if best is None or previous >= duration:
            raise ValueError("Video timeline is empty or exceeds its declared duration")
        if stream.frames and index + 1 < stream.frames:
            raise ValueError("Video decoding ended before the declared frame count")
        frames.append(_sample(*best))
    return frames, duration


def _sample(index, timestamp, frame):
    return Frame(f"F{index:06d}", timestamp, frame.to_ndarray(format="bgr24"))
