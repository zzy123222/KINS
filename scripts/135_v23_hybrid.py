#!/usr/bin/env python
import json

import numpy as np

rng = np.random.default_rng(0)
for m in ("q4", "q8"):
    L = {r["tid"]: r for r in map(json.loads, open(f"results/interventions/confirm_v23_long_{m}.jsonl"))}
    rows = []
    for v in map(json.loads, open(f"results/interventions/confirm_v18_self_{m}.jsonl")):
        e = L.get(v["tid"])
        n16 = float(v["natural_correct"]) if not v["truncated"] else float(bool(e and e["close_pos"] is not None and e["correct_after_close"]))
        t16 = v["natural_tokens"] if not v["truncated"] else (e["close_pos"] if e and e["close_pos"] is not None else (e["total_len"] if e else 16384))
        closed = all(v["commit_closed"]) if v["triggered"] else False
        if v["triggered"] and closed:
            c16, ct = float(np.mean(v["commit_correct"])), float(np.mean(v["commit_tokens"]))
        elif v["triggered"]:
            c16, ct = n16, t16
        else:
            c16, ct = n16, t16
        rows.append((n16, t16, c16, ct, v["triggered"]))
    a = np.array(rows, float); d = a[:, 2] - a[:, 0]
    b = np.array([rng.choice(d, len(d)).mean() for _ in range(5000)])
    print(f"{m}: natural@16k acc {a[:, 0].mean():.3f} tokens {a[:, 1].mean():.0f} | commit@16k (approx.) acc {a[:, 2].mean():.3f} tokens {a[:, 3].mean():.0f} "
          f"| diff {d.mean():+.3f} [{np.quantile(b, .025):+.3f}, {np.quantile(b, .975):+.3f}] | triggered {a[:, 4].mean():.2f}")
