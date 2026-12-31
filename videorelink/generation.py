"""Answer generation from cumulative graph and visual evidence."""

from .evidence import images_for
from .model import Qwen35
from .types import VideoGraph


def generate_answer(question: str, graph: VideoGraph, evidence: dict, model: Qwen35) -> str:
    package = evidence["package"]
    if package is None:
        return ""
    details = {key: value for key, value in package.items()
               if key not in {"nodes", "semantic_edges", "temporal_edges", "segments"}}
    relations = package["semantic_edges"] + package["temporal_edges"]
    prompt = f"""Answer the question using only the supplied VideoReLink evidence.
Question: {question}
Evidence: {details}
Entity descriptions: {package["nodes"]}
Relations: {relations}
Event summaries: {package["segments"]}
Be concise and state uncertainty when evidence is insufficient."""
    return model.generate_text(prompt, images_for(graph, package))
