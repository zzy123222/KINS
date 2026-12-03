#!/usr/bin/env python
import json
from pathlib import Path

import pandas as pd

O = Path("results/meta/revision"); rows = []
for f, model in (("kv_audit_r7.json", "R1-Distill-7B"), ("kv_audit_15_bf16.json", "R1-Distill-1.5B"), ("kv_audit_q4_bf16.json", "Qwen3-4B"),
                 ("kv_audit_15_fp32.json", "R1-Distill-1.5B")):
    if not (O / f).exists():
        continue
    R = pd.DataFrame(json.load(open(O / f)))
    assert (R.cache_len == R.expected_cache_len).all() and (R.close_logit_identity_write == R.close_logit_cached).all()
    assert (R.close_logit_neutral_write != R.close_logit_cached).all()
    rows.append(dict(model=model, precision=R.dtype.iloc[0].replace("torch.", ""), n=len(R), logit_mae=R.vocab_logit_mae.mean(), logit_max=R.vocab_logit_max.max(),
                     close_prob_max_diff=R.close_prob_absdiff.max(), same_top_token=f"{int(R.same_argmax.sum())}/{len(R)}"))
pd.DataFrame(rows).to_csv(O / "kv_numeric.csv", index=False); print(pd.DataFrame(rows).to_string(index=False))
