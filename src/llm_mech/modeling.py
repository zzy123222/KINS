from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from .config import ModelConfig


DTYPE_MAP = {
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


@dataclass
class LoadedModel:
    model: Any
    tokenizer: Any
    device: torch.device


def load_model_and_tokenizer(cfg: ModelConfig, cache_dir: str | None = None) -> LoadedModel:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = DTYPE_MAP.get(cfg.dtype.lower(), torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model_id, trust_remote_code=cfg.trust_remote_code, cache_dir=cache_dir
    )
    kwargs = dict(
        torch_dtype=dtype,
        device_map=cfg.device_map,
        trust_remote_code=cfg.trust_remote_code,
        cache_dir=cache_dir,
    )
    if cfg.attn_implementation:
        kwargs["attn_implementation"] = cfg.attn_implementation
    model = AutoModelForCausalLM.from_pretrained(cfg.model_id, **kwargs)
    model.eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    device = next(model.parameters()).device
    return LoadedModel(model=model, tokenizer=tokenizer, device=device)


def get_decoder_layers(model) -> Any:
    candidates = [
        ("model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
    ]
    for root, leaf in candidates:
        obj = getattr(model, root, None)
        if obj is not None and hasattr(obj, leaf):
            return getattr(obj, leaf)

    obj = getattr(model, "model", None)
    if obj is not None:
        inner = getattr(obj, "model", None)
        if inner is not None and hasattr(inner, "layers"):
            return inner.layers
    raise AttributeError("Could not locate decoder layers. Add an adapter in get_decoder_layers().")


def get_attention_module(layer):
    for name in ("self_attn", "attention", "attn"):
        if hasattr(layer, name):
            return getattr(layer, name)
    raise AttributeError("Could not locate attention module on layer")


def get_mlp_module(layer):
    for name in ("mlp", "feed_forward", "ffn"):
        if hasattr(layer, name):
            return getattr(layer, name)
    raise AttributeError("Could not locate MLP module on layer")


def build_chat_prompt_ids(
    tokenizer,
    user_text: str,
    enable_thinking: bool | None = None,
    force_think_prefix: bool = False,
    think_prefix: str = "<think>\n",
) -> list[int]:
    messages = [{"role": "user", "content": user_text}]
    kwargs = dict(tokenize=True, add_generation_prompt=True, return_tensors=None)
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking
    try:
        ids = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        ids = tokenizer.apply_chat_template(messages, **kwargs)
    if hasattr(ids, "input_ids"):
        ids = ids.input_ids
    elif isinstance(ids, dict):
        ids = ids.get("input_ids", ids)
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    ids = list(map(int, ids))
    if force_think_prefix:
        ids += tokenizer.encode(think_prefix, add_special_tokens=False)
    return ids


def decode_tokens(tokenizer, ids: list[int]) -> str:
    return tokenizer.decode(ids, skip_special_tokens=False)
