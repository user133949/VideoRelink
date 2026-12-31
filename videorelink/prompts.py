"""Render the model inputs from the prompt templates."""

import json
import re
from pathlib import Path

DIRECTORY = Path(__file__).resolve().parents[1] / "prompts"


def render(name, **values):
    template = (DIRECTORY / name).read_text(encoding="utf-8")

    def fill(match):
        value = values[match[1]]
        return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)

    return re.sub(r"{{([A-Z_]+)}}", fill, template)
