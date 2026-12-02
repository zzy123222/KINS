from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Callable
import math

from scipy.stats import beta

from .generation import generate_hf
from .verifier import verify_answer


CUE_PRESETS = {
    "native": "\n</think>\n",
    "nl": "\n\nStop reasoning now. Based on your work so far, provide only the final answer. Put the final answer in \\boxed{...}.",
    "hybrid": "\n</think>\nBased on the reasoning above, stop thinking now and provide only the final answer. Put the final answer in \\boxed{...}.",
}


def resolve_cue(cue: str | None) -> tuple[str, str]:
    if cue is None:
        return "hybrid", CUE_PRESETS["hybrid"]
    if cue in CUE_PRESETS:
        return cue, CUE_PRESETS[cue]
    return "custom", cue


@dataclass
class PrefixPoint:
    problem_id: str
    seed: int
    checkpoint: int
    k: int
    correct_count: int
    q_mean: float
    q_low: float
    q_high: float
    answer_stability: float
    answer_entropy: float
    answers: list[str]
    cue: str = "hybrid"
    prior: str = "uniform"

    def to_dict(self):
        return asdict(self)


def beta_posterior(correct_count: int, k: int, a0: float = 1.0, b0: float = 1.0, ci: float = 0.95):
    a = a0 + correct_count
    b = b0 + k - correct_count
    mean = a / (a + b)
    alpha = (1.0 - ci) / 2.0
    return mean, float(beta.ppf(alpha, a, b)), float(beta.ppf(1.0 - alpha, a, b))


PRIOR_PARAMS = {"uniform": (1.0, 1.0), "jeffreys": (0.5, 0.5)}


def distribution_stats(answers: list[str]) -> tuple[float, float]:
    if not answers:
        return 0.0, 0.0
    counts = {}
    for a in answers:
        key = str(a).strip()
        counts[key] = counts.get(key, 0) + 1
    probs = [c / len(answers) for c in counts.values()]
    stability = max(probs)
    entropy = -sum(p * math.log(max(p, 1e-12)) for p in probs)
    return float(stability), float(entropy)


def evaluate_checkpoint(
    model,
    tokenizer,
    base_prompt_ids: list[int],
    reasoning_prefix_ids: list[int],
    close_cue_ids: list[int],
    *,
    problem_id: str,
    seed: int,
    gold: str,
    answer_type: str,
    checkpoint: int,
    k: int,
    generation_kwargs: dict,
    cue_name: str = "hybrid",
    prior: str = "uniform",
) -> PrefixPoint:
    prompt_ids = base_prompt_ids + reasoning_prefix_ids[:checkpoint] + close_cue_ids
    correct = 0
    answers = []
    for j in range(k):
        res = generate_hf(
            model, tokenizer, prompt_ids,
            seed=seed * 1000 + checkpoint * 13 + j,
            **generation_kwargs,
        )
        ok, pred = verify_answer(res.text, gold, answer_type)
        correct += int(ok)
        answers.append(pred)
    a0, b0 = PRIOR_PARAMS.get(prior, (1.0, 1.0))
    mean, low, high = beta_posterior(correct, k, a0, b0)
    stability, entropy = distribution_stats(answers)
    return PrefixPoint(
        problem_id=problem_id, seed=seed, checkpoint=checkpoint, k=k,
        correct_count=correct, q_mean=mean, q_low=low, q_high=high,
        answer_stability=stability, answer_entropy=entropy, answers=answers,
        cue=cue_name, prior=prior,
    )


def _prefill(model, full_ids: list[int]):
    import torch
    device = next(model.parameters()).device
    x = torch.tensor([full_ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        out = model(input_ids=x, use_cache=True, return_dict=True)
    return out.past_key_values, out.logits[:, -1, :]


def _decode_with_cache(model, tokenizer, past, first_logits, full_ids: list[int],
                       gen_kwargs: dict, batch_size: int = 1):
    import torch
    from .generation import sample_token
    device = next(model.parameters()).device
    B = int(batch_size)
    L = len(full_ids)
    max_new = int(gen_kwargs.get("max_new_tokens", 512))
    do_sample = bool(gen_kwargs.get("do_sample", True))
    eos_id = tokenizer.eos_token_id

    logits = first_logits if first_logits.shape[0] == B else first_logits.expand(B, -1)
    rows = [[] for _ in range(B)]
    finished = torch.zeros(B, dtype=torch.bool, device=device)
    nxt = None
    mask = torch.ones((B, L), dtype=torch.long, device=device)
    with torch.inference_mode():
        for _step in range(max_new):
            if do_sample:
                tok = sample_token(logits, gen_kwargs.get("temperature", 0.6) or 0.6,
                                   gen_kwargs.get("top_p", 0.95) or 0.95,
                                   gen_kwargs.get("top_k", 0) or 0,
                                   gen_kwargs.get("min_p", 0.0) or 0.0, True)
            else:
                tok = logits.argmax(dim=-1)
            tok = tok.reshape(B)
            for b in range(B):
                if not bool(finished[b]):
                    rows[b].append(int(tok[b]))
                    if eos_id is not None and int(tok[b]) == eos_id:
                        finished[b] = True
            if bool(finished.all()):
                break
            nxt = torch.where(finished, torch.full_like(tok, eos_id if eos_id is not None else 0), tok)
            mask = torch.cat([mask, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
            out = model(input_ids=nxt.reshape(B, 1), attention_mask=mask,
                        past_key_values=past, use_cache=True, return_dict=True)
            past = out.past_key_values
            logits = out.logits[:, -1, :]
    return [tokenizer.decode(r, skip_special_tokens=False) for r in rows]


def evaluate_checkpoint_cached(
    model,
    tokenizer,
    base_prompt_ids: list[int],
    reasoning_prefix_ids: list[int],
    close_cue_ids: list[int],
    *,
    problem_id: str,
    seed: int,
    gold: str,
    answer_type: str,
    checkpoint: int,
    k: int,
    generation_kwargs: dict,
    cue_name: str = "hybrid",
    prior: str = "uniform",
    mode: str = "batch",
):
    import copy
    import torch
    from .utils import seed_everything

    full_ids = base_prompt_ids + reasoning_prefix_ids[:checkpoint] + close_cue_ids
    assert len(full_ids) >= 1
    past, first_logits = _prefill(model, full_ids)
    pristine = copy.deepcopy(past) if k > 1 else past

    texts: list[str] = []
    if mode == "batch":
        repeat_ok = True
        if k > 1:
            try:


                pristine.batch_repeat_interleave(k)
            except AttributeError:
                repeat_ok = False
        if repeat_ok:
            seed_everything(seed * 1000 + checkpoint * 13)
            texts = _decode_with_cache(model, tokenizer, pristine, first_logits, full_ids,
                                       generation_kwargs, batch_size=k)
    if not texts:


        for j in range(k):
            seed_everything(seed * 1000 + checkpoint * 13 + j)
            past_j = copy.deepcopy(pristine) if k > 1 else pristine
            texts.append(_decode_with_cache(model, tokenizer, past_j, first_logits, full_ids,
                                            generation_kwargs, batch_size=1)[0])

    correct = 0
    answers = []
    for text in texts:
        ok, pred = verify_answer(text, gold, answer_type)
        correct += int(ok)
        answers.append(pred)
    a0, b0 = PRIOR_PARAMS.get(prior, (1.0, 1.0))
    mean, low, high = beta_posterior(correct, k, a0, b0)
    stability, entropy = distribution_stats(answers)
    return PrefixPoint(
        problem_id=problem_id, seed=seed, checkpoint=checkpoint, k=k,
        correct_count=correct, q_mean=mean, q_low=low, q_high=high,
        answer_stability=stability, answer_entropy=entropy, answers=answers,
        cue=cue_name, prior=prior,
    )


def coarse_checkpoints(reasoning_len: int, step: int) -> list[int]:
    if reasoning_len <= 0:
        return [0]
    pts = list(range(0, reasoning_len + 1, step))
    if pts[-1] != reasoning_len:
        pts.append(reasoning_len)
    return sorted(set(pts))


def stable_sufficiency_onset(points: list[PrefixPoint], threshold: float = 0.8, stability_points: int = 2) -> int | None:
    pts = sorted(points, key=lambda x: x.checkpoint)
    for i in range(len(pts)):
        window = pts[i:i + stability_points]
        if len(window) < stability_points:
            continue
        if all(p.q_mean >= threshold for p in window):
            return pts[i].checkpoint
    return None


def first_crossing_interval(points: list[PrefixPoint], threshold: float = 0.8) -> tuple[int, int] | None:
    pts = sorted(points, key=lambda x: x.checkpoint)
    prev = pts[0] if pts else None
    for p in pts[1:]:
        if prev is not None and prev.q_mean < threshold <= p.q_mean:
            return prev.checkpoint, p.checkpoint
        prev = p
    return None


def find_event_intervals(points: list[PrefixPoint], rise: float = 0.8, drop: float = 0.5,
                          max_events: int = 4) -> list[tuple[int, int, str]]:
    pts = sorted(points, key=lambda x: x.checkpoint)

    def thr(p: PrefixPoint) -> float:
        return min(rise, (p.k + 1.0) / (p.k + 2.0))

    events: list[tuple[int, int, str]] = []
    prev = pts[0] if pts else None
    for p in pts[1:]:
        if prev is None:
            break
        if prev.q_mean < thr(p) <= p.q_mean:
            events.append((prev.checkpoint, p.checkpoint, "rise"))
        if prev.q_mean >= thr(prev) and p.q_mean < drop:
            events.append((prev.checkpoint, p.checkpoint, "drop"))
        prev = p


    if pts and pts[0].q_mean >= thr(pts[0]) and len(pts) > 1:
        events.append((pts[0].checkpoint, pts[1].checkpoint, "rise"))
    drops = [e for e in events if e[2] == "drop"]
    rises = [e for e in events if e[2] == "rise"]

    keep = drops[: max_events]
    if rises:
        keep.append(rises[0])
    keep.sort(key=lambda e: e[0])
    return keep


def refine_grid(lo: int, hi: int, step: int) -> list[int]:
    if hi <= lo:
        return []
    pts = list(range(lo + step, hi, step))
    return pts


def detect_nonmonotonic(points: list[PrefixPoint], high: float = 0.8, drop: float = 0.5) -> bool:
    seen_high = False
    for p in sorted(points, key=lambda x: x.checkpoint):
        if p.q_mean >= high:
            seen_high = True
        elif seen_high and p.q_mean < drop:
            return True
    return False
