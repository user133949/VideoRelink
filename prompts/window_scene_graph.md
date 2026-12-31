# Task

Build one local scene graph from the chronologically ordered video frames in this processing window. Interpret the complete frame sequence as one short temporal unit and return one JSON object that conforms exactly to the supplied schema.

# Window context

{{WINDOW_CONTEXT}}

# Detection observations

The following YOLO detections provide candidate entity regions. Bounding boxes use `[x1, y1, x2, y2]`, and normalized coordinates are relative to the original frame. Detection IDs, frame IDs, and timestamps are authoritative references.

{{DETECTION_CONTEXT}}

# Grounding policy

YOLO is guidance, not an exhaustive inventory. Prioritize participants, manipulated objects, and distinctive scene elements needed to understand the action (for example a stage or a lighting installation). Do not enumerate background texture, individual light rays, every audience member, or abstract events as physical entities.

Use the images to correct YOLO categories and bounding boxes. A detector-bound entity may also supply visual_regions: its model-supplied box replaces the detector boxes for that entity in that frame, while the real Detection IDs retain the guidance provenance. Use visual_regions=[] when the supplied boxes need no correction. A missed entity may have detection_ids=[] and explicit visual_regions. Reject false detections in unresolved_detections; rejecting a detection does not discard a separately grounded visible entity. Never invent Detection IDs.

Provide representative regions, preferably across evidence frames, with tight normalized [x1,y1,x2,y2] boxes in the original image, not a montage. Distinct visible parts of one referent may use multiple regions in the same frame; do not repeat an identical region. A broad scene surface can have a broad box; overlapping or identical boxes alone do not establish that two referents are the same entity. Use consistent concrete category names and appearance descriptions across frames. Put unused/false/ambiguous/incidental detections in unresolved_detections with an honest reason. If no entity can be visually grounded, an empty inventory is valid.

# Entity construction

1. Build a compact inventory of visually grounded, salient entities.
2. Use detections as spatial anchors. Use the image to correct detector categories or reject false detections. Represent each referent once, using its existing detection binding when available. Account for every unused detection in `unresolved_detections` with a concise reason.
3. Group detections from different frames under one entity when the images show the same window-local entity. Keep visually distinct entities separate even when their detector categories match.
4. Assign each entity a lower-snake-case `local_entity_id` and a readable `name` based on stable visible traits such as clothing, color, carried objects, vehicle appearance, or role in the action. Examples include `man_in_black_jacket`, `woman_with_red_backpack`, and `small_brown_dog`.
5. Compose each self-contained `visual_description` from visible physical characteristics useful for distinguishing the entity from others of the same category and recognizing it across frames or windows: hair, facial appearance, clothing, accessories, color, shape, texture, markings, and other distinctive details as applicable. Summarize stable traits and visible variations across the evidence frames.
6. Write each `description` as a natural video-understanding description of the entity in this window. It may summarize appearance, role, actions, interactions, posture, and visible state changes across the evidence frames. Ground both descriptions and structured `attributes` in visible evidence, and use `evidence_frame_ids` to identify the supporting frames.
7. Put every supplied Detection ID in exactly one place: one entity's `detection_ids`, or one `unresolved_detections` entry.
8. An empty detector list does not prove an empty scene. Inspect the images for a small number of salient missed entities with explicit evidence regions.

# Relation construction

1. Extract directed spatial, semantic, action, and interaction relations supported by the complete window, such as `holding`, `walking_with`, `sitting_on`, `next_to`, or `attached_to`.
2. Set `subject_entity_id` and `object_entity_id` to exact `local_entity_id` values declared in `entities`.
3. Express each relation with a specific active predicate in lower snake case.
4. List the frames that visually support each relation in `evidence_frame_ids`.
5. Keep entity identity and relation semantics local to this window; cross-window identity alignment is handled by the next pipeline stage.

# Output fields

- `scene_summary`: a concise description of the setting and main activity across the window.
- `entities`: the distinct window-local entities, their appearance-only `visual_description`, general video-understanding `description`, visible attributes, Detection ID bindings, and evidence frames.
- `relations`: the directed visible relations and their evidence frames.
- `unresolved_detections`: detection observations that cannot be assigned to an entity, with reasons.

# JSON Schema

{{OUTPUT_SCHEMA}}
