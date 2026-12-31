"""Align cumulative graph evidence with its source images."""

from collections import defaultdict
import math

from .operators import time_match


def _number_images(package):
    for index, record in enumerate(package["regions"] + package["full_frames"], 1):
        record["image_number"] = index
    return package


def _relation_evidence(graph, edges, links):
    """Keep context and identify which supporting frames satisfy each temporal link."""
    windows = defaultdict(list)
    sources = set()
    for link in links:
        if "time_radius_seconds" in link:
            windows[link["target_node_ids"][0]].append(link)
            sources.add(link["source_node_ids"][0])
    if not windows or not edges:
        return edges
    observed = {n["node_id"]: sorted({o.timestamp for o in n["observations"]})
                for n in graph.nodes if n["node_id"] in sources}
    result = []
    for edge in edges:
        matches = {}
        for node in (edge["source_node_id"], edge["target_node_id"]):
            for link in windows.get(node, ()):
                anchor = observed[link["source_node_ids"][0]]
                matches[link["inferred_link_id"]] = [
                    f for f in edge["evidence_frame_ids"]
                    if time_match(anchor, [graph.frames[f].timestamp], link["direction"],
                                  link["time_radius_seconds"]) is not None
                ]
        result.append({**edge, "in_window_frame_ids_by_link": matches} if matches else edge)
    return result


def collect(graph, node_ids, frame_ids, links, edge_ids, final_ids):
    def edges(records):
        return [e for e in records if e["edge_id"] in edge_ids and
                e["source_node_id"] in node_ids and e["target_node_id"] in node_ids]

    semantic = _relation_evidence(graph, edges(graph.relations), links)
    temporal = edges(graph.association_edges)
    events = {event["event_id"]: event for event in graph.events}
    known_frames = set(frame_ids)
    for edge in semantic:
        known_frames.update(edge["evidence_frame_ids"])
    nodes, regions = [], []
    for node in graph.nodes:
        key = node["node_id"]
        if key not in node_ids:
            continue
        window = events[node["event_id"]]
        nodes.append({**{k: v for k, v in node.items() if k != "observations"},
                      "time_range": [window["start"], window["end"]]})
        known_frames.update(node["evidence_frame_ids"])
        for attribute in node["attributes"]:
            known_frames.update(attribute["evidence_frame_ids"])
        for i, observation in enumerate(node["observations"]):
            known_frames.add(observation.frame_id)
            regions.append({"visual_region_id": f"{key}/R{i}", "node_id": key,
                            "frame_id": observation.frame_id, "timestamp": observation.timestamp,
                            "bbox": observation.bbox})
    regions.sort(key=lambda region: (region["timestamp"], region["visual_region_id"]))
    inventory = [{"frame_id": f, "timestamp": graph.frames[f].timestamp}
                 for f in sorted(known_frames, key=lambda f: (graph.frames[f].timestamp, f))]
    segments = []
    for segment in graph.visual_segments:
        shown = [f.frame_id for f in segment.frames if f.frame_id in frame_ids]
        if shown:
            segments.append({"segment_id": segment.event_id, "time_range": [segment.start, segment.end],
                             "anchor_id": segment.anchor_id, "frame_ids": shown})
    return _number_images({
        "final_node_ids": sorted(final_ids), "segments": segments,
        "nodes": nodes, "semantic_edges": semantic, "temporal_edges": temporal,
        "inferred_links": list(links), "frame_inventory": inventory, "regions": regions,
        "full_frames": [dict(item) for item in inventory if item["frame_id"] in frame_ids],
    })


def images_for(graph, package):
    images = []
    for region in package["regions"]:
        frame = graph.frames[region["frame_id"]].image
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = region["bbox"]
        images.append(frame[math.floor(y1*h):math.ceil(y2*h), math.floor(x1*w):math.ceil(x2*w)])
    images.extend(graph.frames[item["frame_id"]].image for item in package["full_frames"])
    return images
