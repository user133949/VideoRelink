"""Model interfaces for scene understanding, retrieval, and generation."""

import json
import os
from functools import partial
from pathlib import Path
from typing import Any

from PIL import Image

from .regions import save_token_grids


MODEL_ROOT = Path(os.environ.get("VIDEORELINK_MODEL_ROOT", "models"))
SCENE_GRAPH_MODEL_PATH = MODEL_ROOT / "Qwen3.5-9B"
RETRIEVAL_GENERATION_MODEL_PATH = MODEL_ROOT / "Qwen3.5-35B-A3B"
SEMANTIC_MATCH_MODEL_PATH = MODEL_ROOT / "Qwen3-VL-Embedding-2B"


def _rgb(images):
    return [Image.fromarray(image[:, :, ::-1]) for image in images]


def embedding_model_class():
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel, Qwen3VLPreTrainedModel

    class EmbeddingModel(Qwen3VLPreTrainedModel):
        _checkpoint_conversion_mapping = {}

        def __init__(self, config):
            super().__init__(config)
            self.model = Qwen3VLModel(config)
            self.post_init()

        def forward(self, **inputs):
            return self.model(**inputs)

    return EmbeddingModel


class QwenModel:
    """Load a Qwen model with configurable device and data type settings."""

    max_new_tokens = 2048
    image_pixels = (65536, 1048576)

    def __init__(self, model_path: str | Path, *, device_map: str = "auto",
                 causal: bool = True, local_files_only: bool = True,
                 torch_dtype: Any | None = None) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        dtype = torch.bfloat16 if torch_dtype is None else torch_dtype
        self.processor = AutoProcessor.from_pretrained(
            str(model_path), local_files_only=local_files_only
        )
        loader = AutoModelForImageTextToText if causal else embedding_model_class()
        self.model = loader.from_pretrained(
            str(model_path), local_files_only=local_files_only, device_map=device_map,
            dtype=dtype,
        ).eval()

    def _device(self):
        return next(self.model.parameters()).device

    def generate_text(self, prompt: str, images: list[Any] | None = None) -> str:
        normalized_images = _rgb(images or [])
        content = [{"type": "image"} for image in normalized_images]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
        options = {}
        if normalized_images:
            low, high = self.image_pixels
            options = dict(images=normalized_images, min_pixels=low, max_pixels=high)
        inputs = self.processor(text=[text], return_tensors="pt", **options)
        inputs = {key: value.to(self._device()) if hasattr(value, "to") else value
                  for key, value in inputs.items()}
        remaining = self.model.config.text_config.max_position_embeddings - inputs["input_ids"].shape[1]
        budget = min(self.max_new_tokens, remaining)
        if budget <= 0:
            raise ValueError("The complete multimodal input exceeds the model context")
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=budget, do_sample=False)
        generated = output[:, inputs["input_ids"].shape[1]:]
        if generated.shape[1] == budget and generated[0, -1].item() != self.processor.tokenizer.eos_token_id:
            raise ValueError("Model output reached the generation limit")
        return self.processor.batch_decode(generated, skip_special_tokens=True)[0].strip()

    def generate_json(self, prompt: str, images: list[Any] | None = None) -> dict[str, Any]:
        raw = self.generate_text(prompt + "\nReturn one JSON object and no markdown.", images)
        start, end = raw.find("{"), raw.rfind("}")
        if start < 0 or end < start:
            raise ValueError("Qwen did not return a JSON object")
        value = json.loads(raw[start:end + 1])
        if not isinstance(value, dict):
            raise ValueError("Qwen response must be a JSON object")
        return value


class Qwen35(QwenModel):
    def __init__(self, model_path: str | Path = RETRIEVAL_GENERATION_MODEL_PATH, **kwargs):
        super().__init__(model_path, **kwargs)


class Qwen9B(QwenModel):
    max_new_tokens = 16384
    image_pixels = (65536, 131072)

    def __init__(self, model_path: str | Path = SCENE_GRAPH_MODEL_PATH, **kwargs):
        super().__init__(model_path, **kwargs)

    def generate_scene(self, prompt, frames, directory):
        capture = partial(save_token_grids, directory=directory)
        tower = self.model.model.visual
        with tower.register_forward_hook(capture, with_kwargs=True):
            return self.generate_json(prompt, [frame.image for frame in frames])


class QwenVL2B(QwenModel):
    def __init__(self, model_path: str | Path = SEMANTIC_MATCH_MODEL_PATH, **kwargs):
        super().__init__(model_path, causal=False, **kwargs)

    def embed_text(self, text: str):
        return self._encode([], text)

    def embed_images_joint(self, images: list[Any]):
        if not images:
            raise ValueError("Cannot embed an empty segment")
        return self._encode(images, "Represent the visual scene.")

    def _encode(self, images, text):
        normalized = _rgb(images)
        content = [{"type": "image", "image": image} for image in normalized]
        content.append({"type": "text", "text": text})
        conversation = [
            {"role": "system", "content": [{"type": "text", "text": "Represent the user's input."}]},
            {"role": "user", "content": content},
        ]
        prompt = self.processor.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[prompt], images=normalized or None, padding=True,
            truncation=False, min_pixels=4096, max_pixels=65536, return_tensors="pt"
        )
        inputs = {key: value.to(self._device()) if hasattr(value, "to") else value
                  for key, value in inputs.items()}
        if images and len(inputs["image_grid_thw"]) != len(images):
            raise ValueError("Not all segment frames were encoded")
        if inputs["input_ids"].shape[1] > self.model.config.text_config.max_position_embeddings:
            raise ValueError("Segment exceeds the encoder context")
        with self.torch.inference_mode():
            output = self.model(**inputs, use_cache=False)
        hidden = output.last_hidden_state
        positions = self.torch.arange(inputs["attention_mask"].shape[1], device=self._device())
        last = (inputs["attention_mask"] * positions).max(dim=1).values
        vector = hidden[0, last[0]].float()
        return (vector / vector.norm()).cpu().numpy()
