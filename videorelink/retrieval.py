"""Query planner, feedback loop, and graph operators."""

from typing import Any
import json
import math

from .prompts import render
from .operators import QueryEngine, question_stem
from .evidence import collect, images_for
from .types import VideoGraph

OPERATORS = {"SEARCH", "RELATE", "TEMPORAL", "INTERSECT", "GLOBAL", "VISUAL"}
EVIDENCE_NEEDS = {"ENTITY_DETAIL", "SCENE_CONTEXT", "TEMPORAL_CONTEXT", "MISSING_EVIDENCE"}


def _plan_schema():
    text = {"type": "string", "minLength": 1}
    positive = {"type": "integer", "minimum": 1}

    def step(operator, optional=(), **args):
        fields = {"id": text, "operator": {"const": operator}, **args}
        return {"type": "object", "additionalProperties": False,
                "properties": fields, "required": [key for key in fields if key not in optional]}

    choices = [
        step("SEARCH", query=text, top_k=positive),
        step("RELATE", ("max_hops",), input=text, predicate={"type": ["string", "null"]},
             direction={"enum": ["outgoing", "incoming", "both"]}, max_hops=positive),
        step("TEMPORAL", input=text, direction={"enum": ["forward", "backward"]},
             max_hops=positive),
        step("TEMPORAL", input=text, direction={"enum": ["before", "after", "near"]},
             time_radius_seconds={"type": "number", "exclusiveMinimum": 0}),
        step("INTERSECT", ("time_tolerance_seconds",),
             inputs={"type": "array", "items": text, "minItems": 2, "uniqueItems": True},
             by={"enum": ["node", "window", "entity"]},
             time_tolerance_seconds={"type": "number", "minimum": 0}),
        step("GLOBAL"), step("VISUAL"),
    ]
    return {"type": "object", "additionalProperties": False,
            "properties": {"steps": {"type": "array", "minItems": 1, "items": {"oneOf": choices}},
                           "output": text, "planner_rationale": text},
            "required": ["steps", "output", "planner_rationale"]}


def _validate_plan(plan, question):
    from jsonschema import Draft7Validator

    error = next(Draft7Validator(_plan_schema()).iter_errors(plan), None)
    if error:
        raise ValueError(error.message)
    known = set()
    for step in plan["steps"]:
        for key in ("top_k", "max_hops"):
            if key in step and type(step[key]) is not int:
                raise ValueError(f"{key} must be an integer")
        for key in ("time_tolerance_seconds", "time_radius_seconds"):
            if key in step and not math.isfinite(step[key]):
                raise ValueError(f"{key} must be finite")
        if not step["id"].strip() or step["id"] in known:
            raise ValueError("Step IDs must be nonempty and unique")
        inputs = step.get("inputs", [step["input"]] if "input" in step else [])
        if not set(inputs) <= known:
            raise ValueError("Each input must refer to an earlier step")
        if "query" in step and not step["query"].strip():
            raise ValueError("Empty search query")
        if "time_tolerance_seconds" in step and step["by"] != "window":
            raise ValueError("Time tolerance requires a window intersection")
        known.add(step["id"])
    if plan["output"] not in known:
        raise ValueError("Unknown output step")
    return {**plan, "question": question}


def _planning_context(graph: VideoGraph | None) -> dict[str, Any]:
    if graph is None:
        return {"known_categories": [], "known_predicates": [], "window_count": 0,
                "time_range_seconds": None}
    if graph.visual_segments:
        time_range = [graph.visual_segments[0].start, graph.visual_segments[-1].end]
    elif graph.events:
        time_range = [graph.events[0]["start"], graph.events[-1]["end"]]
    else:
        time_range = None
    return {
        "known_categories": sorted({entity.category for entity in graph.entities.values()}),
        "known_predicates": sorted({relation["predicate"] for relation in graph.relations}),
        "window_count": len(graph.events),
        "time_range_seconds": time_range,
    }


def plan_query(question: str, model, previous_evidence: dict[str, Any] | None = None,
               graph: VideoGraph | None = None) -> dict[str, Any]:
    question = question_stem(question)
    context = _planning_context(graph)
    prompt = render("query_planner.md", QUESTION=question, GRAPH_CONTEXT=context,
                    RETRIEVAL_CONTEXT=previous_evidence, OUTPUT_SCHEMA=_plan_schema())
    plan = _validate_plan(model.generate_json(prompt), question)
    for step in plan["steps"]:
        predicate = step.get("predicate")
        if predicate is not None and predicate not in context["known_predicates"]:
            raise ValueError("Unknown semantic predicate")
    return plan


def execute_plan(graph, plan, semantic_model):
    """Execute one plan independently of the multi-round controller."""
    validated = _validate_plan({k: v for k, v in plan.items() if k != "question"}, plan["question"])
    return QueryEngine(graph, semantic_model, plan["question"]).execute(validated)


def _context_frames(graph, evidence, assessment):
    targets = set(assessment["target_frame_ids"])
    nodes = assessment["target_node_ids"] or (evidence["final_node_ids"] if not targets else [])
    windows = {w["event_id"]: w for w in graph.events}
    for node in evidence["nodes"]:
        if node["node_id"] in nodes:
            window = windows[node["event_id"]]
            targets.update(window.get("coverage_frame_ids", node["evidence_frame_ids"]))
    if not targets:
        targets.update(item["frame_id"] for item in evidence["frame_inventory"])
    if assessment["evidence_need"] == "TEMPORAL_CONTEXT":
        segments = graph.visual_segments
        indices = [i for i, group in enumerate(segments)
                   if any(frame.frame_id in targets for frame in group.frames)]
        for index in indices:
            for group in segments[max(index - 1, 0):index + 2]:
                targets.update(frame.frame_id for frame in group.frames)
    return targets


def _sufficient(question, evidence, graph, model):
    prompt = render("evidence_sufficiency.md", USER_QUERY=question)
    prompt += "\n\n" + json.dumps(evidence, ensure_ascii=False)
    verdict = model.generate_json(prompt, images_for(graph, evidence))
    required = {"Analysis", "EvidenceNeed", "TargetNodeIDs", "TargetFrameIDs", "GraphSearchHint"}
    if set(verdict) != required or verdict["EvidenceNeed"] not in EVIDENCE_NEEDS:
        raise ValueError("invalid evidence assessment schema")
    if not isinstance(verdict["Analysis"], str) or not verdict["Analysis"].strip():
        raise ValueError("evidence assessment requires Analysis")
    node_ids, frame_ids = verdict["TargetNodeIDs"], verdict["TargetFrameIDs"]
    if not isinstance(node_ids, list) or not all(isinstance(item, str) for item in node_ids):
        raise ValueError("TargetNodeIDs must be a string array")
    if not isinstance(frame_ids, list) or not all(isinstance(item, str) for item in frame_ids):
        raise ValueError("TargetFrameIDs must be a string array")
    if len(node_ids) > 12 or len(frame_ids) > 12:
        raise ValueError("evidence assessment selected too many targets")
    valid_nodes = {node["node_id"] for node in evidence["nodes"]}
    valid_frames = {frame["frame_id"] for frame in evidence["frame_inventory"]}
    if set(node_ids) - valid_nodes or set(frame_ids) - valid_frames:
        raise ValueError("evidence assessment references unknown IDs")
    hint = verdict["GraphSearchHint"]
    if verdict["EvidenceNeed"] == "MISSING_EVIDENCE":
        if not isinstance(hint, str) or not hint.strip():
            raise ValueError("MISSING_EVIDENCE requires GraphSearchHint")
        hint = hint.strip()
    elif hint is not None:
        raise ValueError("Only MISSING_EVIDENCE accepts GraphSearchHint")
    return {"analysis": verdict["Analysis"].strip(),
            "evidence_need": verdict["EvidenceNeed"],
            "target_node_ids": list(dict.fromkeys(node_ids)),
            "target_frame_ids": list(dict.fromkeys(frame_ids)),
            "graph_search_hint": hint}


def retrieve_with_feedback(question, graph, retriever, semantic_model, *, max_rounds=10):
    """Assess cumulative evidence and request supplemental plans only for missing facts."""
    if type(max_rounds) is not int or max_rounds < 1:
        raise ValueError("max_rounds must be a positive integer")
    engine = QueryEngine(graph, semantic_model, question)
    rounds, node_ids, frame_ids = [], set(), set()
    edge_ids, final_ids = set(), set()
    previous = None
    termination = "max_rounds"
    package = None
    for _ in range(max_rounds):
        if not graph.nodes and not graph.visual_segments:
            break
        plan = plan_query(question, retriever, previous, graph)
        step_result = engine.execute(plan)
        assessments = []
        rounds.append({"plan": plan, "evidence": step_result, "assessments": assessments})
        node_ids.update(step_result["evidence_ids"])
        frame_ids.update(step_result["selected_frames"])
        edge_ids.update(step_result["edge_ids"])
        final_ids.update(step_result["output_node_ids"])
        while True:
            package = collect(graph, node_ids, frame_ids, engine.links, edge_ids, final_ids)
            assessment = _sufficient(question, package, graph, retriever)
            assessments.append(assessment)
            need = assessment["evidence_need"]
            if need == "ENTITY_DETAIL":
                termination = need
                break
            if need == "MISSING_EVIDENCE":
                break
            added = _context_frames(graph, package, assessment) - frame_ids
            assessment["added_frame_ids"] = sorted(added)
            if not added:
                termination = "context_exhausted"
                break
            frame_ids.update(added)
        if need != "MISSING_EVIDENCE":
            break
        previous = {
            "graph_search_hint": assessment["graph_search_hint"],
            "current_evidence": {
                "nodes": [{k: node[k] for k in ("node_id", "name", "description", "time_range")}
                          for node in package["nodes"]],
                "final_node_ids": package["final_node_ids"],
                "semantic_edges": package["semantic_edges"],
                "temporal_edges": package["temporal_edges"],
                "inferred_links": package["inferred_links"],
                "segments": package["segments"], "frames": package["full_frames"],
                "analysis": assessment["analysis"],
            },
            "previous_plans": [r["plan"]["steps"] for r in rounds],
        }
    if not node_ids and not frame_ids:
        termination, package = "no_evidence", None
    return {"rounds": rounds, "termination": termination, "package": package,
            "sufficient": termination == "ENTITY_DETAIL",
            "evidence_ids": [n["node_id"] for n in package["nodes"]] if package else [],
            "selected_frames": [f["frame_id"] for f in package["full_frames"]] if package else []}
