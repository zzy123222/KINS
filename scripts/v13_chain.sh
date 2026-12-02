#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
source scripts/_guard.sh
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
M=$1; LOG=logs/v13_chain_q${M}.log; CFG=configs/confirm_c_qwen3_${M}b.yaml
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
if [ "$M" = 8 ]; then GPU=24000; GPU_GEN=28000; RAM=24; else GPU=14000; GPU_GEN=18000; RAM=14; fi
TR=results/behavioral/confirm_c_q${M}_trajs.jsonl; AT=results/prefix_sufficiency/confirm_c_q${M}_native.jsonl
step() { name=$1; gpu=$2; shift 2
  for a in $(seq 1 6); do
    wait_resources $gpu $RAM; log "START $name (attempt $a; $(gpu_choice); RAM avail $(mem_avail_gb) GB)"
    "$@" >> logs/v13_q${M}_$name.out 2>&1 && { log "DONE $name"; return 0; }
    log "FAIL $name; retry"; sleep $((150 + RANDOM % 90))
  done; log "GIVE UP $name"; return 1; }
step gen $GPU_GEN $PY scripts/02b_generate_batched.py --config $CFG --problems data/processed/confirm_c_problems.jsonl --out $TR --resume || exit 1
log "trajectories: $(wc -l < $TR)"
step mask $GPU $PY scripts/84_answer_mask_necessity.py --config $CFG --trajectories $TR --max-n 150 --resume --out results/interventions/confirm_v13_mask_q${M}.jsonl
$PY scripts/86_confirm_v6.py results/interventions/confirm_v13_mask_q${M}.jsonl > results/interventions/confirm_v13_mask_analysis_q${M}.txt 2>&1
$PY scripts/78_v4_candidates.py --trajectories $TR --out-prefix results/behavioral/confirm_c_q${M}_cand --shards 1 --max-cand 300 >> $LOG 2>&1
step atlas $GPU $PY scripts/03_build_prefix_atlas.py --config $CFG --trajectories results/behavioral/confirm_c_q${M}_cand_shard0.jsonl --cue native --rollout-mode cached --densify-gray --resume --out $AT || exit 1
step insert $GPU $PY scripts/92_answer_insertion.py --config $CFG --trajectories $TR --prefix-atlas $AT --max-n 150 --resume --out results/interventions/confirm_v13_insert_q${M}.jsonl
$PY scripts/94_confirm_v9.py results/interventions/confirm_v13_insert_q${M}.jsonl > results/interventions/confirm_v13_insert_analysis_q${M}.txt 2>&1
log "chain complete"
