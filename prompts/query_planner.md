# Task

Compile the user's video question into one small, executable graph-query plan. Return exactly one JSON object conforming to the supplied schema.

For Anchor Skip questions, direct video-segment retrieval is always an available
part of the retrieval process, through the `VISUAL` operator.
Include it by default so ordered full frames can contribute
evidence. Omit it only when the answer is driven primarily by a
multi-step graph relation or another graph-only composition whose direct segment
view is unlikely to discriminate the answer. When the capability is available,
the executor keeps a fixed similarity ranking for the original question and reads
it in pages; do not provide a segment query or segment ranking.

# User question

{{QUESTION}}

# Graph planning context

{{GRAPH_CONTEXT}}

This object is a compact inventory of the graph, not retrieved evidence and not an
answer to the question:

- `known_predicates` is the exact relation vocabulary currently executable by
  `RELATE`. When the requested relation has a clear equivalent in this list, use
  that exact lower-snake-case value. Use `null` only when no listed predicate is a
  reliable match; never invent a predicate.
- `known_categories` lists entity categories present in the graph. Use these terms
  to ground concise `SEARCH` queries, while retaining question attributes needed
  to distinguish instances (for example, `elderly man` rather than only `person`).
- `window_count` and `time_range_seconds` describe the available temporal scope.
  Use them to decide whether local, temporal, or whole-video evidence is needed;
  do not fabricate window IDs, timestamps, or unsupported filters.
- Empty or null fields mean that the inventory was unavailable. In that case,
  produce the best valid plan without assuming that a predicate/category exists.

# Retrieval continuation context

{{RETRIEVAL_CONTEXT}}

When this value is not null, previous retrieval was insufficient. Generate only a new supplemental plan guided by `graph_search_hint` and the current evidence summary. Do not repeat a previous plan merely with renamed step IDs. The supplemental plan is executed independently and its evidence will be merged with earlier rounds.

For Anchor Skip continuation, `VISUAL` automatically reads
the next lower-ranked page. Refine only the graph plan; a repeated graph plan
can still accompany new segment evidence.

When aligned cached visual regions are supplied with a supplemental request, use
them only to refine what entity, action, relation, or time range should be retrieved
next. Do not answer the user question and do not replace the graph query plan with
a visual conclusion.

# Operator semantics

- `SEARCH` performs semantic search only over window-node `description` text and returns Top-K anchor nodes. Write a short English search query that describes the desired entity, action, or state.
- `RELATE` first follows an exact window-local semantic edge. If no exact edge matches, execution automatically performs a bounded local relaxation (up to two semantic hops, then same-window co-occurrence). Use an exact predicate from the available graph vocabulary when it is reliable; otherwise set `predicate` to null. Direction is `outgoing`, `incoming`, or `both`. Use `max_hops` to add bounded local semantic context.
- `TEMPORAL` follows same-Entity-ID temporal continuity edges with direction `forward` or `backward` and `max_hops`. It also accesses events and entities around an anchor through the independent timeline, without requiring a graph edge or the same Entity ID. Direction is `before`, `after`, or `near`. Set a positive `time_radius_seconds` from the question's temporal scope: use a short radius for immediate before/after questions and a broader radius for causes or extended events, bounded by the available `time_range_seconds`.
- `INTERSECT` combines at least two previous results by `node`, `window`, or `entity`. For `by=window`, set `time_tolerance_seconds` to the allowed co-occurrence distance; execution first checks the exact window and only uses this time tolerance when the exact intersection is empty. Omit `time_tolerance_seconds` for strict legacy behavior or non-window intersections.
- `GLOBAL` selects representative evidence across the video.
- `VISUAL` retrieves video segments by similarity to the original question.

# Planning rules

1. Keep `SEARCH` simple. Do not invent score fusion, Entity IDs, Window IDs, timestamps, filters, or unsupported operators. Independent segment retrieval is requested through `VISUAL`.
2. Use the fewest steps that can obtain the required evidence.
3. Every `input` or `inputs` value must reference an earlier step ID. `output` must reference a declared step.
4. Local fact questions normally need `SEARCH`; relation questions normally need `SEARCH → RELATE`. Use `TEMPORAL` with `forward` or `backward` only for changes to the same entity. Use `TEMPORAL` with `before`, `after`, or `near` when the question asks what happened before, after, or near an event and the surrounding evidence may involve other entities. Multi-condition questions may use multiple `SEARCH` steps followed by `INTERSECT`.
5. Use multi-hop `RELATE` only when nearby structure is genuinely required. Keep `max_hops` small, normally 1–3.
6. Relaxed matches are candidate evidence only. Do not plan subsequent steps as if co-occurrence or temporal proximity proves a semantic relation; visual evidence must verify the candidate.
7. `GLOBAL` is a graph retrieval operator at the same level as the other operators. For whole-video summarization, broad event understanding, or a request covering the entire video, select it as a `GLOBAL` step.
8. `planner_rationale` is one concise sentence describing the evidence path, not hidden chain-of-thought.
9. Include `VISUAL` for the normal evidence path. Omit it
   only when the graph plan itself supplies the decisive multi-hop or compositional
   evidence and direct segment context would add little.

# JSON Schema

{{OUTPUT_SCHEMA}}
