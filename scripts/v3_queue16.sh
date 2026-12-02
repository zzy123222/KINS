#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
LOG=logs/v3_queue16.log
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
wait_free() { while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$f" -ge "$1" ] && return 0; sleep $((60 + RANDOM % 60)); done; }
until grep -q "queue 0 complete" logs/v3_queue15_0.log 2>/dev/null && grep -q "queue 1 complete" logs/v3_queue15_1.log 2>/dev/null; do sleep 120; done
log "both shards done; merging pool"
$PY - <<'EOF' >> $LOG 2>&1
import json
from llm_mech.utils import read_jsonl
B="results/behavioral"; P="results/prefix_sufficiency"
seen=set(); n=0
with open(f"{B}/pool7b2_trajs.jsonl","w") as f:
    for src in ("pool7b_trajs.jsonl","sentinel7bB2_shard0_trajs.jsonl","sentinel7bB2_shard1_trajs.jsonl"):
        for t in read_jsonl(f"{B}/{src}"):
            k=(t["problem_id"],int(t["seed"]))
            if k in seen: continue
            seen.add(k); f.write(json.dumps(t)+"\n"); n+=1
print("pool7b2 trajs",n)
seen=set(); m=0
with open(f"{P}/pool7b2_native.jsonl","w") as f:
    for src in ("pool7b_native.jsonl","sentinel7bB2_shard0_native.jsonl","sentinel7bB2_shard1_native.jsonl"):
        for r in read_jsonl(f"{P}/{src}"):
            if r.get("cue","native")!="native": continue
            k=(r["problem_id"],int(r["seed"]),int(r["checkpoint"]))
            if k in seen: continue
            seen.add(k); f.write(json.dumps(r)+"\n"); m+=1
print("pool7b2 atlas rows",m)
EOF
C7="--config configs/sentinel_7b_exp.yaml --trajectories results/behavioral/pool7b2_trajs.jsonl --prefix-atlas results/prefix_sufficiency/pool7b2_native.jsonl --answer-basis artifacts/answer_basis_7b.npz"
for a in $(seq 1 100); do wait_free 19500; log "START 7b_big_L13-14 (attempt $a)"
  $PY scripts/57_rescue_matrix_v3.py $C7 --layers 13-14 --k 4 --gap 32 --max-pairs 150 --resume --conditions M0,M1,M2,C1,C2,C4,C5 \
    --pairs-out results/interventions/pairs_v3_7bbig.jsonl --out results/interventions/rescue_matrix_v3_7bbig_L13-14_gap32.jsonl >> logs/v3q16_big.log 2>&1 && { log "DONE"; break; }
  log "FAIL; retry"; sleep 120; done
$PY scripts/58_analyze_v3.py --runs results/interventions/rescue_matrix_v3_7bbig_L13-14_gap32.jsonl >> logs/v3q16_big_analysis.log 2>&1
log "queue 16 complete"
