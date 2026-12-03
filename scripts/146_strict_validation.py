#!/usr/bin/env python
import importlib.util
import json
import random

from transformers import AutoTokenizer

spec = importlib.util.spec_from_file_location("sm", "scripts/143_strict_mask.py"); sm = importlib.util.module_from_spec(spec); spec.loader.exec_module(sm)
SETS = {"R1-1.5B": ("confirm_c_1p5b", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "/home/zzy/Public_Analysis/CS_mech_2/hf_cache"),
        "R1-7B": ("confirm_c_7b", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "/home/zzy/Public_Analysis/CS_mech_2/hf_cache"),
        "Qwen3-4B": ("confirm_c_q4", "Qwen/Qwen3-4B", "/home/zzy/.cache/huggingface/hub"),
        "Qwen3-8B": ("confirm_c_q8", "Qwen/Qwen3-8B", "/home/zzy/.cache/huggingface/hub"),
        "R1-Llama-8B": ("confirm_c_l8", "/home/zzy/Public_Analysis/CS_mech_2/models/DeepSeek-R1-Distill-Llama-8B", None)}
used = {json.loads(l)["tid"].split("__")[0] for l in open("results/meta/revision/marker_sample.jsonl")}
rng = random.Random(11); out = []
for lab, (tr, mid, cache) in SETS.items():
    tok = AutoTokenizer.from_pretrained(mid, local_files_only=True, cache_dir=cache)
    T = [json.loads(l) for l in open(f"results/behavioral/{tr}_trajs.jsonl")]
    T = [t for t in T if t.get("is_correct") and not t.get("is_truncated") and t["problem_id"] not in used]
    rng.shuffle(T); seen = set()
    for t in T:
        if t["problem_id"] in seen:
            continue
        seen.add(t["problem_id"])
        text = "".join(tok.decode([i]) for i in t["output_token_ids"][: int(t["reasoning_end"])]).replace("Ġ", " ").replace("Ċ", "\n")
        ms = list(sm.STRICT.finditer(text))
        o = dict(model=lab, tid=f"{t['problem_id']}__s{t['seed']}", gold=str(t["gold"]), n_strict=len(ms), first=ms[0].start() if ms else None,
                 n_chars=len(text), ctx=text[max(0, ms[0].start() - 60): ms[0].start() + 60] if ms else text[-150:])
        out.append(o)
        if sum(x["model"] == lab for x in out) == 20:
            break
with open("results/meta/revision/strict_sample.jsonl", "w") as f:
    for i, o in enumerate(out):
        o["id"] = i; f.write(json.dumps(o, ensure_ascii=False) + "\n")
for o in out:
    print(f"#{o['id']} {o['model'][:6]} g={o['gold'][:14]} n={o['n_strict']} {'@' + str(o['first']) if o['first'] is not None else 'END'}/{o['n_chars']} | "
          + o["ctx"].replace("\n", " "))
