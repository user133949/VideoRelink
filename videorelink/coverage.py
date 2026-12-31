"""Representative subgraph selection by weighted marginal coverage."""

from dataclasses import dataclass
from typing import Any
import re


@dataclass(frozen=True)
class _Candidate:
    candidate_id: str
    node_ids: tuple[str, ...]
    features: frozenset[str]
    time_rank: int


def _words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _jaccard_distance(left, right):
    union = left | right
    return 0.0 if not union else 1.0 - len(left & right) / len(union)


def _phase(index: int, count: int) -> str:
    if count == 1:
        return "only"
    if index == 0:
        return "start"
    if index == count - 1:
        return "end"
    return "middle"


def _relation_signature(edge: dict[str, Any], nodes: dict[str, dict[str, Any]]) -> str:
    source = nodes[edge["source_node_id"]]["entity_id"]
    target = nodes[edge["target_node_id"]]["entity_id"]
    return f"{source}|{edge.get('predicate')}|{target}"


def _feature_weight(feature):
    return {"entity": 3, "entity_phase": 2, "relation": 4, "relation_change": 3,
            "scene_segment": 3, "scene_change": 2, "time_bin": 3, "window": 1,
            "temporal_link": 1}[feature.split(":", 1)[0]]


def _salience(
    node_id: str,
    nodes: dict[str, dict[str, Any]],
    track_lengths: dict[str, int],
    degree: dict[str, int],
) -> tuple[int, int, int, str]:
    node = nodes[node_id]
    return (
        track_lengths[node["entity_id"]],
        degree.get(node_id, 0),
        int(bool(node.get("description"))),
        node_id,
    )


def representative_nodes(graph, nodes, max_nodes=24):
    """Choose a compact set spanning scene changes, entity tracks and relations."""
    if not nodes:
        return set()
    events = sorted(graph.events, key=lambda event: (event["start"], event["event_id"]))
    window_ids = [event["event_id"] for event in events]
    window_rank = {window_id: index for index, window_id in enumerate(window_ids)}
    nodes_by_window: dict[str, list[str]] = {window_id: [] for window_id in window_ids}
    tracks: dict[str, list[str]] = {}
    for node_id, node in nodes.items():
        nodes_by_window[node["event_id"]].append(node_id)
        tracks.setdefault(node["entity_id"], []).append(node_id)
    for values in nodes_by_window.values():
        values.sort()
    for values in tracks.values():
        values.sort(key=lambda node_id: (window_rank[nodes[node_id]["event_id"]], node_id))
    track_lengths = {entity_id: len(values) for entity_id, values in tracks.items()}
    scene_segments, scene_change_windows = {}, set()
    scene_catalog = {event["event_id"]: {"tokens": _words(event["summary"])} for event in events}
    segment = 0
    previous_tokens: set[str] | None = None
    for window_id in window_ids:
        tokens = scene_catalog[window_id]["tokens"]
        if previous_tokens is not None and _jaccard_distance(previous_tokens, tokens) >= 0.45:
            segment += 1
            scene_change_windows.add(window_id)
        scene_segments[window_id] = segment
        previous_tokens = tokens

    semantic_edges = list(graph.relations)
    temporal_edges = list(graph.association_edges)
    degree: dict[str, int] = {}
    relation_by_window: dict[str, set[str]] = {window_id: set() for window_id in window_ids}
    for edge in [*semantic_edges, *temporal_edges]:
        for endpoint in (edge["source_node_id"], edge["target_node_id"]):
            degree[endpoint] = degree.get(endpoint, 0) + 1
    for edge in semantic_edges:
        relation_by_window[nodes[edge["source_node_id"]]["event_id"]].add(_relation_signature(edge, nodes))
    changed_relations = {}
    previous = None
    for window_id in window_ids:
        current = relation_by_window[window_id]
        changed_relations[window_id] = set() if previous is None else current ^ previous
        previous = current
    node_features = {}
    for entity_id, track in tracks.items():
        for index, node_id in enumerate(track):
            window_id = nodes[node_id]["event_id"]
            bin_index = min(
                7,
                window_rank[window_id] * 8 // max(1, len(window_ids)),
            )
            features = {
                f"entity:{entity_id}",
                f"entity_phase:{entity_id}:{_phase(index, len(track))}",
                f"window:{window_id}",
                f"time_bin:{bin_index}",
                f"scene_segment:{scene_segments[window_id]}",
            }
            if window_id in scene_change_windows:
                features.add(f"scene_change:{window_id}")
            for signature in changed_relations[window_id]:
                features.add(f"relation_change:{window_id}:{signature}")
            node_features[node_id] = frozenset(features)

    candidates = []
    for node_id in sorted(nodes):
        candidates.append(
            _Candidate(
                f"node:{node_id}", (node_id,), node_features[node_id],
                window_rank[nodes[node_id]["event_id"]],
            )
        )
    for edge in semantic_edges:
        source, target = edge["source_node_id"], edge["target_node_id"]
        window_id = nodes[source]["event_id"]
        signature = _relation_signature(edge, nodes)
        features = set(node_features[source] | node_features[target])
        features.add(f"relation:{signature}")
        if signature in changed_relations[window_id]:
            features.add(f"relation_change:{window_id}:{signature}")
        candidates.append(
            _Candidate(
                f"semantic:{edge['edge_id']}", (source, target),
                frozenset(features), window_rank[window_id],
            )
        )
    for edge in temporal_edges:
        source, target = edge["source_node_id"], edge["target_node_id"]
        features = set(node_features[source] | node_features[target])
        features.add(f"temporal_link:{edge['edge_id']}")
        candidates.append(
            _Candidate(
                f"temporal:{edge['edge_id']}", (source, target),
                frozenset(features),
                min(
                    window_rank[nodes[source]["event_id"]],
                    window_rank[nodes[target]["event_id"]],
                ),
            )
        )

    selected_nodes: set[str] = set()
    selected_units: set[str] = set()
    covered_features = set()

    def add_candidate(candidate):
        selected_nodes.update(candidate.node_ids)
        selected_units.add(candidate.candidate_id)
        covered_features.update(candidate.features)

    nonempty_windows = [window_id for window_id in window_ids if nodes_by_window[window_id]]
    anchor_windows = list(dict.fromkeys(nonempty_windows[:1] + nonempty_windows[-1:]))
    for window_id in anchor_windows:
        if len(selected_nodes) >= max_nodes:
            break
        anchor = max(
            nodes_by_window[window_id],
            key=lambda node_id: _salience(node_id, nodes, track_lengths, degree),
        )
        candidate = next(item for item in candidates if item.candidate_id == f"node:{anchor}")
        if len(selected_nodes | set(candidate.node_ids)) <= max_nodes:
            add_candidate(candidate)

    while len(selected_nodes) < min(max_nodes, len(nodes)):
        feasible = []
        for candidate in candidates:
            if candidate.candidate_id in selected_units:
                continue
            added = set(candidate.node_ids) - selected_nodes
            if len(selected_nodes) + len(added) > max_nodes:
                continue
            new_features = set(candidate.features) - covered_features
            if not added and not new_features:
                continue
            gain = sum(_feature_weight(value) for value in new_features)
            cost = max(1, len(added))
            score = gain / cost
            feasible.append(
                (
                    score,
                    gain,
                    -cost,
                    -candidate.time_rank,
                    candidate.candidate_id,
                    candidate,
                )
            )
        if not feasible:
            break
        best_record = max(feasible)
        if best_record[1] <= 0:
            break
        best = best_record[-1]
        add_candidate(best)
    return selected_nodes
