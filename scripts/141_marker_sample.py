#!/usr/bin/env python
import json
import random
import re

from transformers import AutoTokenizer

MARK = ["\\boxed{", "final answer", "Final Answer", "Therefore,"]
SETS = {"R1-1.5B": ("confirm_c_1p5b", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "/home/zzy/Public_Analysis/CS_mech_2/hf_cache"),
        "R1-7B": ("confirm_c_7b", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "/home/zzy/Public_Analysis/CS_mech_2/hf_cache"),
        "Qwen3-4B": ("confirm_c_q4", "Qwen/Qwen3-4B", "/home/zzy/.cache/huggingface/hub"),
        "Qwen3-8B": ("confirm_c_q8", "Qwen/Qwen3-8B", "/home/zzy/.cache/huggingface/hub"),
        "R1-Llama-8B": ("confirm_c_l8", "/home/zzy/Public_Analysis/CS_mech_2/models/DeepSeek-R1-Distill-Llama-8B", None)}
rng = random.Random(7); out = []
for lab, (tr, mid, cache) in SETS.items():
    tok = AutoTokenizer.from_pretrained(mid, local_files_only=True, cache_dir=cache)
    T = [json.loads(l) for l in open(f"results/behavioral/{tr}_trajs.jsonl")]
    T = [t for t in T if t.get("is_correct") and not t.get("is_truncated")]
    rng.shuffle(T); seen = set()
    for t in T:
        if t["problem_id"] in seen:
            continue
        seen.add(t["problem_id"])
        text = tok.decode(t["output_token_ids"][: int(t["reasoning_end"])], skip_special_tokens=True)
        pos = [i for m in MARK for i in [text.find(m)] if i >= 0]
        first = min(pos) if pos else None
        gold = str(t["gold"]).strip()
        cand = None
        if len(gold) <= 25:
            sents = [(m.start(), m.group(0)) for m in re.finditer(r"[^.\n]*" + re.escape(gold) + r"[^.\n]*", text)]
            sents = [(s, x) for s, x in sents if (first is None or s < first - 40) and re.search(r"answer|so |thus|therefore|hence|=", x, re.I)]
            cand = sents[0] if sents else None
        out.append(dict(model=lab, tid=f"{t['problem_id']}__s{t['seed']}", gold=gold, n_chars=len(text), first=first,
                        ctx=None if first is None else text[max(0, first - 90): first + 50], cand_pos=cand[0] if cand else None,
                        cand=cand[1][-110:] if cand else None))
        if sum(o["model"] == lab for o in out) == 20:
            break
with open("results/meta/revision/marker_sample.jsonl", "w") as f:
    for i, o in enumerate(out):
        o["id"] = i; f.write(json.dumps(o, ensure_ascii=False) + "\n")
for o in out:
    c = (o["ctx"] or "-").replace("\n", " ")
    e = (o["cand"] or "").replace("\n", " ")
    print(f"#{o['id']} {o['model']} gold={o['gold'][:20]} first={o['first']}/{o['n_chars']} | {c}" + (f" || EARLIER@{o['cand_pos']}: {e}" if e else ""))
