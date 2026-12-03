#!/usr/bin/env python
import glob
import json
import platform
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch
import transformers
import yaml
from transformers import AutoTokenizer

O = Path("results/meta/revision")
HF, HUB = "/home/zzy/Public_Analysis/CS_mech_2/hf_cache", "/home/zzy/.cache/huggingface/hub"
MODELS = [("DeepSeek-R1-Distill-Qwen-1.5B", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", HF, "configs/confirm_c_1p5b.yaml"),
          ("DeepSeek-R1-Distill-Qwen-7B", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", HF, "configs/confirm_c_7b.yaml"),
          ("Qwen3-4B", "Qwen/Qwen3-4B", HUB, "configs/confirm_c_qwen3_4b.yaml"), ("Qwen3-8B", "Qwen/Qwen3-8B", HUB, "configs/confirm_c_qwen3_8b.yaml"),
          ("Qwen3-4B-Base", "Qwen/Qwen3-4B-Base", HUB, None),
          ("DeepSeek-R1-Distill-Llama-8B", "/home/zzy/Public_Analysis/CS_mech_2/models/DeepSeek-R1-Distill-Llama-8B", None, None)]
rows = []
for name, mid, cache, cfgf in MODELS:
    if cache:
        snap = sorted(glob.glob(f"{cache}/models--{mid.replace('/', '--')}/snapshots/*"))
        rev = Path(snap[-1]).name if snap else "unknown"
    else:
        idx = Path(mid) / "model.safetensors.index.json"
        rev = "local copy; sha256(model.safetensors.index.json)=" + subprocess.run(["sha256sum", str(idx)], capture_output=True, text=True).stdout.split()[0][:16] if idx.exists() else "local copy"
    tok = AutoTokenizer.from_pretrained(mid, local_files_only=True, cache_dir=cache)
    ids = tok.encode("</think>", add_special_tokens=False)
    cfg = (yaml.safe_load(open(cfgf)) or {}).get("model", {}) if cfgf and Path(cfgf).exists() else {}
    rows.append(dict(model=name, hf_id=mid if cache else "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", revision=rev, closing_token="</think>",
                     closing_token_id=ids[0] if len(ids) == 1 else str(ids), precision=cfg.get("dtype", "bfloat16"),
                     attention=cfg.get("attn_implementation") or "Transformers default (sdpa)",
                     thinking_mode="enable_thinking=True (chat template)" if name.startswith("Qwen3") and "Base" not in name else "chat template default"))
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().replace("\n", "; ")
SW = dict(model="software", hf_id=f"Python {platform.python_version()}", revision=f"PyTorch {torch.__version__}", closing_token=f"Transformers {transformers.__version__}",
          closing_token_id=f"CUDA {torch.version.cuda}", precision="", attention="", thinking_mode=f"GPUs: {gpu}")
E = pd.DataFrame(rows + [SW]); E.to_csv(O / "environment.csv", index=False); print(E.to_string(index=False))


commit = lambda t: subprocess.run(["git", "rev-list", "-n", "1", t], capture_output=True, text=True).stdout.strip()[:7]
TAG = {"v22": "v22-plan-frozen", "v23": "v22-plan-frozen", "v24": "v24-plan-frozen", "v25": "v24-plan-frozen", "v26": "v24-plan-frozen", "v27": "v24-plan-frozen",
       "v29": "v29-plan-frozen", "v30": "v30-plan-frozen", "v31A": "v31-plan-frozen", "v31B": "v31-plan-frozen"}
tagc = lambda p: commit(TAG.get(p, f"{p}-plan-frozen"))
MN = {"r7": "R1-Distill-7B", "q4": "Qwen3-4B", "q8": "Qwen3-8B", "l8 (v25C)": "R1-Distill-Llama-8B"}
X = []
M = pd.read_csv("results/meta/meta_tests.csv")
for r in M.itertuples():
    X.append(dict(plan=r.plan, hypothesis=f"{r.claim}: {r.contrast}", model=r.model, dataset=r.data, endpoint=f"close_within_{r.endpoint}", n=r.n, estimate=r.effect,
                  ci_level="95%", ci_lower=r.lo, ci_upper=r.hi, p_value=r.p, q_value=r.q_global, q_scope="global BH over 49", preregistered=True,
                  included_in_synthesis=True, source_file="results/meta/meta_tests.csv"))
for f, plan_of, ds, ep in (("v22_v23_tests.csv", None, "MATH", "see hypothesis"), ("v30_tests.csv", "v30", "MATH", "close_within_512"),
                           ("v31_tests.csv", None, "MATH", None)):
    D = pd.read_csv(O / f)
    for r in D.itertuples():
        plan = plan_of or (r.plan if "plan" in D else ("v31A" if str(r.hypothesis)[:2] in ("H1", "H2", "H3") else "v31B"))
        eq = "~0" in str(r.hypothesis)
        X.append(dict(plan=plan, hypothesis=r.hypothesis, model=MN.get(r.model, r.model), dataset=ds, endpoint=ep or r.endpoint, n=r.n, estimate=r.mean,
                      ci_level="90% (TOST)" if eq else "95%", ci_lower=r.lo, ci_upper=r.hi, p_value=r.p, q_value=r.q, q_scope="BH within plan and model",
                      preregistered=True, included_in_synthesis=False, source_file=f"results/meta/revision/{f}"))
B7 = pd.read_csv(O / "v27_baselines.csv")
for r in B7.itertuples():
    for kind, p_, q_ in (("non-inferiority (-0.05)", r.p_noninf, r.q_noninf), ("superiority", r.p_sup, r.q_sup)):
        X.append(dict(plan="v27", hypothesis=f"self-statement commit vs {r.method}: {kind}", model=r.model, dataset=r.data, endpoint="accuracy", n=r.n,
                      estimate=r.diff, ci_level="", ci_lower=None, ci_upper=None, p_value=p_, q_value=q_, q_scope="BH within plan",
                      preregistered=True, included_in_synthesis=False, source_file="results/meta/revision/v27_baselines.csv"))
EQ = pd.read_csv(O / "equivalence_margins.csv")
for _, r in EQ.iterrows():
    X.append(dict(plan=str(r.hypothesis).split()[0], hypothesis=r.hypothesis + " (TOST +-0.08)", model=r.model, dataset="", endpoint="closure", n=r.n,
                  estimate=r["diff"], ci_level="90% (TOST)", ci_lower=r.ci90_lo, ci_upper=r.ci90_hi, p_value=r["p_TOST_0.08"], q_value=None,
                  q_scope="TOST within plan", preregistered=True, included_in_synthesis=False, source_file="results/meta/revision/equivalence_margins.csv"))
T = pd.read_csv(O / "v30_tost.csv")
for r in T.itertuples():
    X.append(dict(plan="v30", hypothesis=f"{r.contrast} ~0 (TOST +-0.08, additional)", model=MN.get(r.model, r.model), dataset="MATH", endpoint="close_within_512",
                  n=r.n, estimate=r.mean, ci_level="90% (TOST)", ci_lower=r.ci90_lo, ci_upper=r.ci90_hi, p_value=r.p_TOST, q_value=r.q_TOST, q_scope="BH within model",
                  preregistered=False, included_in_synthesis=False, source_file="results/meta/revision/v30_tost.csv"))
X = pd.DataFrame(X)
X["frozen_commit"] = [" / ".join(tagc(q if q.startswith("v31") else q.rstrip("ABCD")) for q in dict.fromkeys(str(p).split("+"))) for p in X.plan]
X.to_csv(O / "all_tests_index.csv", index=False); print("tests indexed:", len(X)); print(X.groupby(["plan"]).size().to_string())


tex = Path("paper/appendix_tables.tex").read_text(encoding="utf-8")
L = []
for k, tb in enumerate(re.finditer(r"\\caption\{(.*?)\}.*?\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", tex, flags=re.S), 1):
    cap = re.sub(r"\s+", " ", tb.group(1))[:160]
    body = re.sub(r"\\(toprule|midrule|bottomrule|hline)", "", tb.group(2))
    rows_ = [[re.sub(r"\\[a-zA-Z]+\{?|[{}$]", "", c).strip() for c in r.split("&")] for r in (x.strip() for x in body.split("\\\\")) if r]
    if not rows_:
        continue
    head = rows_[0]
    for r in rows_[1:]:
        L.append(dict(table=f"C.{k}", caption=cap, **{f"col{i + 1}_{h}"[:40]: v for i, (h, v) in enumerate(zip(head, r))}))
pd.DataFrame(L).to_csv(O / "tables_C1_C8_long.csv", index=False); print("rows in Tables C.1-C.8:", len(L))
