#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
source scripts/_guard.sh
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
M=$1; LOG=logs/v8_chain_${M}.log
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
if [ "$M" = 15 ]; then CFG=configs/confirm_c_1p5b.yaml; GPU=9000; GPU_GEN=10000; RAM=8
else CFG=configs/confirm_c_7b.yaml; GPU=20000; GPU_GEN=21000; RAM=20; fi
TR=results/behavioral/confirm_d_${M}_trajs.jsonl
AT=results/prefix_sufficiency/confirm_d_${M}_native.jsonl
step() { name=$1; gpu=$2; shift 2
  for a in $(seq 1 200); do
    wait_resources $gpu $RAM; log "START $name (attempt $a; RAM avail $(mem_avail_gb) GB, GPU free $(gpu_free_mb) MB)"
    "$@" >> logs/v8_${M}_$name.out 2>&1 && { log "DONE $name"; return 0; }
    log "FAIL $name; retry"; sleep $((150 + RANDOM % 90))
  done; log "GIVE UP $name"; return 1; }
step gen $GPU_GEN $PY scripts/02b_generate_batched.py --config $CFG --problems data/processed/confirm_d_gsm8k_problems.jsonl --out $TR --resume || exit 1
log "trajectories: $(wc -l < $TR)"
step mask $GPU $PY scripts/84_answer_mask_necessity.py --config $CFG --trajectories $TR --max-n 150 --resume --out results/interventions/confirm_v8_mask_${M}.jsonl
$PY scripts/78_v4_candidates.py --trajectories $TR --out-prefix results/behavioral/confirm_d_${M}_cand --shards 1 --max-cand 200 >> $LOG 2>&1
step atlas $GPU $PY scripts/03_build_prefix_atlas.py --config $CFG --trajectories results/behavioral/confirm_d_${M}_cand_shard0.jsonl --cue native --rollout-mode cached --densify-gray --resume --out $AT || exit 1
step cf $GPU $PY scripts/80_counterfactual_answer_donor.py --config $CFG --trajectories $TR --prefix-atlas $AT --k 8 --answer-steps 256 --max-pairs 80 --resume --out results/interventions/confirm_v8_cf_${M}.jsonl
$PY scripts/90_confirm_v8.py results/interventions/confirm_v8_mask_${M}.jsonl results/interventions/confirm_v8_cf_${M}.jsonl $M > results/interventions/confirm_v8_analysis_${M}.txt 2>&1
log "chain complete"
