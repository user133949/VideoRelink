"""Partition video frames into visually coherent events."""

import cv2
import numpy as np

from .types import Event, Frame


def _unit(vector: np.ndarray) -> np.ndarray:
    if hasattr(vector, "detach"):
        vector = vector.detach().float().cpu().numpy()
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError("semantic embedding must be finite and non-zero")
    return vector / norm


def _ssim_and_hsv(left: np.ndarray, right: np.ndarray) -> tuple[float, float]:
    """Return structural and HSV-histogram differences between two frames."""
    a = cv2.resize(left, (256, 144), interpolation=cv2.INTER_AREA)
    b = cv2.resize(right, (256, 144), interpolation=cv2.INTER_AREA)
    gray_a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    blur = lambda value: cv2.GaussianBlur(value, (11, 11), 1.5)
    mean_a, mean_b = blur(gray_a), blur(gray_b)
    var_a = np.maximum(blur(gray_a * gray_a) - mean_a * mean_a, 0)
    var_b = np.maximum(blur(gray_b * gray_b) - mean_b * mean_b, 0)
    covariance = blur(gray_a * gray_b) - mean_a * mean_b
    ssim = ((2 * mean_a * mean_b + 6.5025) * (2 * covariance + 58.5225) /
            ((mean_a * mean_a + mean_b * mean_b + 6.5025) *
             (var_a + var_b + 58.5225)))
    hsv_a = cv2.calcHist([cv2.cvtColor(a, cv2.COLOR_BGR2HSV)], [0, 1, 2], None,
                         [16, 8, 8], [0, 180, 0, 256, 0, 256]).ravel()
    hsv_b = cv2.calcHist([cv2.cvtColor(b, cv2.COLOR_BGR2HSV)], [0, 1, 2], None,
                         [16, 8, 8], [0, 180, 0, 256, 0, 256]).ravel()
    hsv_a /= max(float(hsv_a.sum()), 1.0)
    hsv_b /= max(float(hsv_b.sum()), 1.0)
    return float(1 - ssim[5:-5, 5:-5].mean()), float(1 - cv2.compareHist(hsv_a, hsv_b, cv2.HISTCMP_CORREL))


def partition_events(frames: list[Frame], *, duration: float | None = None,
                     ssim_threshold: float = 0.90,
                     hsv_threshold: float = 0.75) -> list[Event]:
    """Split frames at adjacent visual changes."""
    if not frames:
        return []
    if duration is None:
        spacing = frames[-1].timestamp - frames[-2].timestamp if len(frames) > 1 else 1.0
        duration = frames[-1].timestamp + spacing
    bounds = [0.0] + [(a.timestamp + b.timestamp) / 2 for a, b in zip(frames, frames[1:])] + [duration]
    starts = [0]
    for index in range(1, len(frames)):
        d_ssim, d_hsv = _ssim_and_hsv(frames[index - 1].image, frames[index].image)
        if d_ssim > ssim_threshold or d_hsv > hsv_threshold:
            starts.append(index)
    starts.append(len(frames))
    events: list[Event] = []
    for event_index, (start, end) in enumerate(zip(starts, starts[1:])):
        chunk = frames[start:end]
        events.append(Event(
            event_id=f"EV{event_index:04d}",
            start=bounds[start],
            end=bounds[end],
            frames=chunk,
        ))
    return events


class HistoricalSpan:
    def __init__(self, tolerance=1e-8):
        self.basis = []
        self.tolerance = tolerance

    def residual(self, vector):
        result = np.asarray(_unit(vector), dtype=np.float64)
        for _ in range(2):
            for basis in self.basis:
                result -= np.dot(result, basis) * basis
        return result

    def add(self, vector):
        residual = self.residual(vector)
        norm = np.linalg.norm(residual)
        if norm > self.tolerance:
            self.basis.append(residual / norm)


def segment_events(events: list[Event], embedder, *, segments_per_event: int = 3,
                   local_threshold: float = 0.80, context_threshold: float = 0.50) -> list[Event]:
    """Split each event into equal segments and keep Full segments by LT/CD.

    The first segment is always Full. Later segments are retained when local
    transition or context drift indicates new semantics. Returned events carry
    the selected segment frames and an in-memory ``semantic_feature`` attribute.
    """
    if type(segments_per_event) is not int or segments_per_event < 1:
        raise ValueError("segments_per_event must be positive")
    selected: list[Event] = []
    for event in events:
        count = min(segments_per_event, len(event.frames))
        start_time = event.start
        end_time = event.end
        duration = max(end_time - start_time, 0.0)
        boundaries = [start_time + duration * index / count for index in range(count + 1)]
        groups: list[tuple[int, list[Frame]]] = []
        for index in range(count):
            left, right = boundaries[index], boundaries[index + 1]
            group = [frame for frame in event.frames
                     if left <= frame.timestamp < right or
                     (index == count - 1 and left <= frame.timestamp <= right)]
            if group:
                groups.append((index, group))
        if not groups:
            continue
        vectors = [_unit(embedder.embed_images_joint([frame.image for frame in group]))
                   for _, group in groups]
        all_segments = [Event(f"{event.event_id}-P{segment_index:02d}", boundaries[segment_index],
                              boundaries[segment_index + 1], group, vector)
                        for (segment_index, group), vector in zip(groups, vectors)]
        event.visual_segments = all_segments
        history = HistoricalSpan()
        previous = None
        for segment, vector in zip(all_segments, vectors):
            if (previous is None or float(np.dot(vector, previous)) < local_threshold or
                    np.linalg.norm(history.residual(vector)) > context_threshold):
                selected.append(segment)
                history = HistoricalSpan()
            segment.anchor_id = selected[-1].event_id
            history.add(vector)
            previous = vector
    return selected
