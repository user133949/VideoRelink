"""Window-local graph traversal and segment retrieval."""

from bisect import bisect_left, bisect_right
from collections import defaultdict, deque
from math import isclose
from statistics import median
import re

from .coverage import representative_nodes
from .events import _unit


def question_stem(question: str) -> str:
    """Use the stem for planning and segment ranking, keeping choices for assessment."""
    choices = re.search(r"(?<!\S)(?:\(A\)|A[.):])\s+.+?(?<!\S)(?:\(B\)|B[.):])\s+", question, re.S)
    return question[:choices.start()].strip() if choices and choices.start() else question.strip()


def _adjacency(edges):
    result = defaultdict(list)
    for edge in edges:
        a, b = edge["source_node_id"], edge["target_node_id"]
        result[a].append((b, edge, "outgoing"))
        result[b].append((a, edge, "incoming"))
    return result


def _within_radius(distance, radius):
    """Allow rounding at the inclusive upper bound when subtracting frame times."""
    return distance <= radius or isclose(distance, radius, rel_tol=0, abs_tol=1e-9)


def time_match(anchor, candidate, direction, radius):
    """Return the nearest qualifying pair of observed times and their distance."""
    if direction == "after":
        i = bisect_right(candidate, anchor[-1])
        if i == len(candidate):
            return None
        start, end = anchor[-1], candidate[i]
    elif direction == "before":
        i = bisect_left(candidate, anchor[0])
        if not i:
            return None
        start, end = anchor[0], candidate[i - 1]
    else:
        _, start, end = min((abs(a - b), a, b) for a in anchor for b in candidate)
    distance = abs(end - start)
    if _within_radius(distance, radius):
        return distance, start, end
    return None


def _paths(seeds, adjacency, direction, hops, traversed, first_predicate=None):
    """Find shortest paths, restricting only the first hop to the requested predicate."""
    paths = {}
    queue = deque((node, node, []) for node in sorted(seeds))
    while queue:
        source, node, path = queue.popleft()
        if len(path) >= hops:
            continue
        for target, edge, orientation in adjacency[node]:
            if direction not in ("both", orientation):
                continue
            if not path and first_predicate is not None and first_predicate != edge.get("predicate"):
                continue
            traversed.add(edge["edge_id"])
            if target in paths or target == source:
                continue
            next_path = path + [edge["edge_id"]]
            paths[target] = (source, next_path)
            # Every seed is already queued at depth zero, even when it is also a hit.
            if target not in seeds:
                queue.append((source, target, next_path))
    return paths


class QueryEngine:
    def __init__(self, graph, encoder, question):
        self.graph = graph
        self.encoder = encoder
        self.question = question_stem(question)
        self.nodes = {n["node_id"]: n for n in graph.nodes}
        self.semantic = _adjacency(graph.relations)
        self.temporal = _adjacency(graph.association_edges)
        self.observed = {key: sorted({o.timestamp for o in n.get("observations", [])})
                         for key, n in self.nodes.items()}
        self.time = {key: median(times) if times else sum(self.nodes[key]["coverage_interval"]) / 2
                     for key, times in self.observed.items()}
        self.ranking = None
        self.offset = 0
        self.links = []
        self.link_keys = set()
        self.descriptions = {}

    def _candidate(self, step, sources, target, confidence, *, edges=(), distance=None,
                   matched_times=None):
        link = {
            "operator": step["operator"],
            "source_node_ids": sorted(sources), "target_node_ids": [target],
            "supporting_edge_ids": list(edges), "requires_visual_verification": True,
            "confidence": round(confidence, 6), "temporal_distance_seconds": distance,
        }
        if matched_times is not None:
            link.update(direction=step["direction"], time_radius_seconds=step["time_radius_seconds"],
                        source_timestamp=matched_times[0], target_timestamp=matched_times[1])
        self.step_links.append(link)

    def _search(self, step):
        query = _unit(self.encoder.embed_text(step["query"]))
        scores = []
        for key, node in self.nodes.items():
            if key not in self.descriptions:
                self.descriptions[key] = _unit(self.encoder.embed_text(node["description"]))
            score = float(query @ self.descriptions[key])
            scores.append({"node_id": key, "score": score})
        scores.sort(key=lambda item: (-item["score"], self.time[item["node_id"]], item["node_id"]))
        return scores[:step["top_k"]]

    def _follow(self, step, paths, weak):
        for target, (source, edges) in paths.items():
            if source in weak and source != target:
                self._candidate(step, [source], target, min(0.65, weak[source] * 0.85), edges=edges)
        return set(paths)

    def _relate(self, seeds, step, weak):
        direction = step["direction"]
        # Shared intermediates must remain reachable from each distinct origin.
        matches = set()
        for source in sorted(seeds):
            paths = _paths({source}, self.semantic, direction, step.get("max_hops", 1),
                           self.traversed, step["predicate"])
            matches.update(self._follow(step, paths, weak))
        if matches:
            return matches
        for origin in sorted(seeds):
            paths = _paths({origin}, self.semantic, direction, 2, self.traversed)
            for target, (source, edges) in paths.items():
                self._candidate(step, [source], target, 0.78 if len(edges) == 1 else 0.68,
                                edges=edges)
            matches.update(paths)
        if matches:
            return matches
        windows = defaultdict(list)
        for key in seeds:
            windows[self.nodes[key]["event_id"]].append(key)
        for key, node in self.nodes.items():
            sources = windows.get(node["event_id"])
            if sources and key not in seeds:
                distance = min(abs(self.time[key] - self.time[source]) for source in sources)
                self._candidate(step, sources, key, 0.55, distance=distance)
                matches.add(key)
        return matches

    def _temporal(self, seeds, step, weak):
        direction = step["direction"]
        if direction in ("forward", "backward"):
            orientation = "outgoing" if direction == "forward" else "incoming"
            paths = _paths(seeds, self.temporal, orientation, step["max_hops"], self.traversed)
            return self._follow(step, paths, weak)
        radius = step["time_radius_seconds"]
        matches = set()
        for key, times in self.observed.items():
            if not times:
                continue
            candidates = []
            for source in seeds:
                if key == source or not self.observed[source]:
                    continue
                match = time_match(self.observed[source], times, direction, radius)
                if match is not None:
                    distance, start, end = match
                    candidates.append((distance, source, start, end))
            if candidates:
                distance, source, start, end = min(candidates)
                self._candidate(step, [source], key, 0.4 + 0.25 * (1 - distance / radius),
                                distance=distance, matched_times=(start, end))
                matches.add(key)
        return matches

    def _intersect(self, groups, step, unverified):
        field = {"node": "node_id", "window": "event_id", "entity": "entity_id"}[step["by"]]
        common = set.intersection(*({self.nodes[n][field] for n in group} for group in groups))
        result = {n for group in groups for n in group if self.nodes[n][field] in common}
        # An exact intersection inherits uncertainty only within the matching group.
        uncertain = {}
        for ref in step["inputs"]:
            for n, confidence in unverified[ref].items():
                key = self.nodes[n][field]
                uncertain[key] = min(confidence, uncertain.get(key, 1.0))
        for n in result:
            key = self.nodes[n][field]
            if key in uncertain:
                unverified[step["id"]][n] = uncertain[key]
        tolerance = step.get("time_tolerance_seconds", 0)
        if result or not tolerance or not all(groups):
            return result
        for i, group in enumerate(groups):
            for key in sorted(group):
                nearest = [min((abs(self.time[key] - self.time[n]), n) for n in other)
                           for j, other in enumerate(groups) if i != j]
                distance = max(d for d, _ in nearest)
                if _within_radius(distance, tolerance):
                    self._candidate(step, {n for _, n in nearest if n != key}, key,
                                    0.55 + 0.15 * (1 - distance / tolerance), distance=distance)
                    result.add(key)
        return result

    def _visual(self, page_size=3):
        if self.ranking is None:
            query = _unit(self.encoder.embed_text(self.question))
            self.ranking = sorted(
                [(float(query @ _unit(segment.semantic_feature)), segment)
                 for segment in self.graph.visual_segments],
                key=lambda pair: (-pair[0], pair[1].start, pair[1].event_id),
            )
        page = self.ranking[self.offset:self.offset + page_size]
        self.offset += len(page)
        return [{"segment_id": segment.event_id, "score": score,
                 "anchor_id": segment.anchor_id or segment.event_id,
                 "time_range": [segment.start, segment.end],
                 "frame_ids": [f.frame_id for f in segment.frames]} for score, segment in page]

    def execute(self, plan):
        results, steps, frames = {}, [], set()
        first_link = len(self.links)
        unverified, selected_edges = {}, set()
        for step in plan["steps"]:
            operator = step["operator"]
            record = {"id": step["id"], "operator": operator}
            seeds = results.get(step.get("input"), set())
            weak = unverified.get(step.get("input"), {})
            self.traversed, self.step_links = set(), []
            unverified[step["id"]] = {}
            if operator == "SEARCH":
                record["scores"] = self._search(step)
                nodes = {item["node_id"] for item in record["scores"]}
            elif operator == "RELATE":
                nodes = self._relate(seeds, step, weak)
            elif operator == "TEMPORAL":
                nodes = self._temporal(seeds, step, weak)
            elif operator == "INTERSECT":
                groups = [results[key] for key in step["inputs"]]
                nodes = self._intersect(groups, step, unverified)
            elif operator == "GLOBAL":
                nodes = representative_nodes(self.graph, self.nodes)
                self.traversed.update(e["edge_id"] for e in self.graph.relations + self.graph.association_edges
                                      if e["source_node_id"] in nodes and e["target_node_id"] in nodes)
            elif operator == "VISUAL":
                page = self._visual()
                record["segments"] = page
                frames.update(f for hit in page for f in hit["frame_ids"])
                segments = {hit["anchor_id"] for hit in page}
                nodes = {n for n, node in self.nodes.items() if node["event_id"] in segments}
            else:
                raise ValueError(f"Unknown operator {operator}")
            # Preserve existing relations inside a retrieved subgraph without expanding it.
            if operator == "SEARCH" or (operator == "TEMPORAL" and "time_radius_seconds" in step):
                scope = seeds | nodes
                context = {edge["edge_id"] for key in nodes
                           for other, edge, _ in self.semantic[key] if other in scope}
                record["context_edge_ids"] = sorted(context)
                selected_edges.update(context)
            for link in self.step_links:
                target = link["target_node_ids"][0]
                pending = unverified[step["id"]]
                pending[target] = max(pending.get(target, 0.0), link["confidence"])
                identity = (link["operator"], tuple(link["source_node_ids"]),
                            tuple(link["target_node_ids"]), tuple(link["supporting_edge_ids"]),
                            link.get("direction"), link.get("time_radius_seconds"),
                            link.get("source_timestamp"), link.get("target_timestamp"),
                            link["temporal_distance_seconds"], link["confidence"])
                if identity not in self.link_keys:
                    self.link_keys.add(identity)
                    self.links.append({"inferred_link_id": f"L{len(self.links)}", **link})
            selected_edges.update(self.traversed)
            record["edge_ids"] = sorted(self.traversed)
            results[step["id"]] = nodes
            record["node_ids"] = sorted(nodes)
            steps.append(record)
        return {"operator_trace": steps, "output_node_ids": sorted(results[plan["output"]]),
                "evidence_ids": sorted(set.union(*results.values())),
                "edge_ids": sorted(selected_edges),
                "selected_frames": sorted(frames, key=lambda f: self.graph.frames[f].timestamp),
                "inferred_links": self.links[first_link:]}
