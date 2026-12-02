#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
source scripts/_guard.sh
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
LOG=logs/v6_attn.log
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
step() { name=$1; gpu=$2; ram=$3; shift 3
  for a in $(seq 1 100); do wait_resources $gpu $ram; log "START $name (attempt $a; RAM avail $(mem_avail_gb) GB, GPU free $(gpu_free_mb) MB)"
    "$@" >> logs/v6_attn_$name.out 2>&1 && { log "DONE $name"; return 0; }
    log "FAIL $name; retry"; sleep $((120 + RANDOM % 60)); done; return 1; }
step attn15 12000 8 $PY scripts/87_attention_to_answer.py --config configs/discovery_a_r1_qwen_1_5b.yaml --trajectories results/behavioral/paper2_all8_trajs.jsonl --layers 14,15,16,17,18,19 --max-n 100 --out results/closing_state/attn_answer_1p5b.csv
step attn7 26000 20 $PY scripts/87_attention_to_answer.py --config configs/sentinel_7b_exp.yaml --trajectories results/behavioral/pool7b2_trajs.jsonl --layers 15,16,18 --max-n 100 --out results/closing_state/attn_answer_7b.csv
log "queue complete"
