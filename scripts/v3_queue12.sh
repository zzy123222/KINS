#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
Q=$1; LOG=logs/v3_queue12_$Q.log
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
wait_free() { while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$f" -ge "$1" ] && return 0; sleep $((60 + RANDOM % 40)); done; }
step() { name=$1; need=$2; shift 2
  for a in $(seq 1 60); do wait_free $need; log "START $name (attempt $a)"
    "$@" >> logs/v3q12_$name.log 2>&1 && { log "DONE $name"; return 0; }
    log "FAIL $name; retry"; sleep $((60 + RANDOM % 60)); done; log "GIVE UP $name"; }
if [ "$Q" = BASE ]; then
  CFG=configs/base_qwen25math_1p5b.yaml; TR=results/behavioral/base_qwen25math_confirmB_trajs.jsonl; AT=results/prefix_sufficiency/base_qwen25math_confirmB_nl.jsonl
  ACT=artifacts/activations/base_confirmB_nl; GATE=results/behavioral/base_confirmB_nl_gate.csv; TOK="<|endoftext|>"
else
  CFG=configs/discovery_a_r1_qwen_1_5b.yaml; TR=results/behavioral/confirm_b_trajs.jsonl; AT=results/prefix_sufficiency/confirm_b_nl.jsonl
  ACT=artifacts/activations/distill_confirmB_nl; GATE=results/behavioral/distill_confirmB_nl_gate.csv; TOK="</think>"
fi
step act_$Q 8000 $PY scripts/04_extract_activations.py --config $CFG --trajectories $TR --prefix-atlas $AT --outdir $ACT --layers all
step gate_$Q 8000 $PY scripts/43_extract_termination_gate.py --config $CFG --trajectories $TR --prefix-atlas $AT --out $GATE --gate-token "$TOK" --atlas-cue nl
log "queue $Q complete"
