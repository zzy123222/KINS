from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
import math

import torch

from .utils import seed_everything


@dataclass
class GenerationResult:
    prompt_ids: list[int]
    output_ids: list[int]
    text: str
    finish_reason: str


class GateLogitRecorder:

    def __init__(self, token_id: int, targets: dict[str, int]):
        self.token_id = int(token_id)
        self.targets = {str(k): int(v) for k, v in targets.items()}
        self.records: dict[str, dict[str, float | int]] = {}

    def observe(self, step: int, logits: torch.Tensor) -> None:
        labels = [name for name, target in self.targets.items() if int(step) == target]
        if not labels:
            return
        z = logits[0].detach().float()
        token_logit = z[self.token_id]
        others = torch.cat([z[:self.token_id], z[self.token_id + 1:]])
        record = {
            "logit": float(token_logit.item()),
            "rel": float((token_logit - torch.logsumexp(others, dim=0)).item()),
            "rank": int((z > token_logit).sum().item()),
            "prob": float(torch.softmax(z, dim=-1)[self.token_id].item()),
            "step": int(step),
        }
        for name in labels:
            self.records[name] = record.copy()

    def to_fields(self, reasoning_end: int) -> dict[str, float | int | bool | None]:
        out: dict[str, float | int | bool | None] = {}
        for name, target in self.targets.items():
            closed_before = int(reasoning_end) < target
            record = self.records.get(name)
            observed = record is not None and not closed_before
            prefix = f"g_at_{name}"
            out[f"{prefix}_target_step"] = target
            out[f"{prefix}_observed"] = observed
            out[f"closed_before_{name}"] = closed_before
            out[prefix] = record["logit"] if observed else None
            out[f"g_rel_at_{name}"] = record["rel"] if observed else None
            out[f"g_rank_at_{name}"] = record["rank"] if observed else None
            out[f"g_prob_at_{name}"] = record["prob"] if observed else None
        return out


_LEGACY_GATE_SUFFIX = {"logit": "g_at_{n}", "rel": "g_rel_at_{n}", "rank": "g_rank_at_{n}",
                       "prob": "g_prob_at_{n}", "observed": "g_at_{n}_observed",
                       "closed_before": "closed_before_{n}"}


def normalize_gate_fields(row: dict) -> dict:
    out = dict(row)
    for key, value in row.items():
        if not key.startswith("g") or "_" not in key:
            continue
        head, _, suffix = key.partition("_")
        n = head[1:]
        if not n.isdigit() or suffix not in _LEGACY_GATE_SUFFIX:
            continue
        out.setdefault(_LEGACY_GATE_SUFFIX[suffix].format(n=n), value)
    return out


def _top_p_filter(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    if top_p >= 1.0:
        return logits
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    probs = torch.softmax(sorted_logits, dim=-1)
    cum = torch.cumsum(probs, dim=-1)
    remove = cum > top_p
    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False
    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
    out = torch.full_like(logits, float("-inf"))
    out.scatter_(-1, sorted_indices, sorted_logits)
    return out


def _top_k_filter(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    if top_k <= 0 or top_k >= logits.shape[-1]:
        return logits
    threshold = torch.topk(logits, top_k, dim=-1).values[..., -1, None]
    return logits.masked_fill(logits < threshold, float("-inf"))


def _min_p_filter(logits: torch.Tensor, min_p: float) -> torch.Tensor:
    if min_p <= 0:
        return logits
    probs = torch.softmax(logits, dim=-1)
    pmax = probs.max(dim=-1, keepdim=True).values
    return logits.masked_fill(probs < min_p * pmax, float("-inf"))


def sample_token(
    logits: torch.Tensor,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 0,
    min_p: float = 0.0,
    do_sample: bool = True,
) -> torch.Tensor:
    if not do_sample or temperature <= 0:
        return logits.argmax(dim=-1)
    x = logits / max(temperature, 1e-6)
    x = _top_k_filter(x, top_k)
    x = _top_p_filter(x, top_p)
    x = _min_p_filter(x, min_p)
    probs = torch.softmax(x, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def generate_hf(
    model,
    tokenizer,
    prompt_ids: list[int],
    *,
    seed: int,
    temperature: float,
    top_p: float,
    top_k: int = 0,
    max_new_tokens: int = 4096,
    do_sample: bool = True,
) -> GenerationResult:
    seed_everything(seed)
    device = next(model.parameters()).device
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    kwargs = dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature if do_sample else None,
        top_p=top_p if do_sample else None,
        top_k=top_k if top_k > 0 else None,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )
    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    with torch.inference_mode():
        seq = model.generate(**kwargs)[0].tolist()
    out = seq[len(prompt_ids):]
    eos = tokenizer.eos_token_id
    finish_reason = "eos" if eos is not None and eos in out else "length"
    return GenerationResult(prompt_ids=prompt_ids, output_ids=out,
                            text=tokenizer.decode(out, skip_special_tokens=False),
                            finish_reason=finish_reason)


def generate_manual(
    model,
    tokenizer,
    prompt_ids: list[int],
    *,
    seed: int,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 0,
    min_p: float = 0.0,
    max_new_tokens: int = 4096,
    do_sample: bool = True,
    step_callback=None,
    logits_callback=None,
) -> GenerationResult:
    seed_everything(seed)
    device = next(model.parameters()).device
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    past = None
    generated: list[int] = []
    eos_id = tokenizer.eos_token_id
    finish_reason = "length"

    with torch.inference_mode():
        for step in range(max_new_tokens):
            if step_callback is not None:
                step_callback(step)
            if past is None:
                cur_ids = input_ids
            else:
                cur_ids = torch.tensor([[generated[-1]]], dtype=torch.long, device=device)
            outputs = model(
                input_ids=cur_ids,
                attention_mask=attention_mask,
                past_key_values=past,
                use_cache=True,
                return_dict=True,
            )
            past = outputs.past_key_values
            logits = outputs.logits[:, -1, :]
            if logits_callback is not None:
                logits_callback(step, logits)
            nxt = sample_token(logits, temperature, top_p, top_k, min_p, do_sample)
            token = int(nxt.item())
            generated.append(token)
            attention_mask = torch.cat(
                [attention_mask, torch.ones((1, 1), dtype=attention_mask.dtype, device=device)], dim=1
            )
            if eos_id is not None and token == eos_id:
                finish_reason = "eos"
                break

    text = tokenizer.decode(generated, skip_special_tokens=False)
    return GenerationResult(prompt_ids=prompt_ids, output_ids=generated, text=text, finish_reason=finish_reason)


def find_subsequence(seq: list[int], sub: list[int]) -> int | None:
    if not sub:
        return None
    for i in range(0, len(seq) - len(sub) + 1):
        if seq[i:i + len(sub)] == sub:
            return i
    return None


def infer_reasoning_end(tokenizer, output_ids: list[int]) -> int:
    close_ids = tokenizer.encode("</think>", add_special_tokens=False)
    idx = find_subsequence(output_ids, close_ids)
    if idx is not None:
        return idx
    return len(output_ids)
