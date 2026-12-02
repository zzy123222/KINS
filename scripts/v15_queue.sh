#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
source scripts/_guard.sh
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
M=$1; LOG=logs/v15_q${M}.log; CFG=configs/confirm_c_qwen3_${M}b.yaml
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
if [ "$M" = 8 ]; then GPU=24000; RAM=24; else GPU=14000; RAM=14; fi
step() { name=$1; shift
  for a in $(seq 1 6); do
    wait_resources $GPU $RAM; log "START $name (attempt $a; $(gpu_choice); RAM avail $(mem_avail_gb) GB)"
    "$@" >> logs/v15_q${M}_$name.out 2>&1 && { log "DONE $name"; return 0; }
    log "FAIL $name; retry"; sleep $((150 + RANDOM % 90))
  done; log "GIVE UP $name"; return 1; }
TR=results/behavioral/confirm_f_q${M}_all_trajs.jsonl; AT=results/prefix_sufficiency/confirm_f_q${M}_native.jsonl
O=results/interventions
C="--config $CFG --trajectories $TR --prefix-atlas $AT --k 8 --gap 32 --max-pairs 150 --resume"
step A $PY scripts/57_rescue_matrix_v3.py $C --answer-basis none --layers 6-7 --conditions M0,M1,C1,C4 --pairs-out $O/pairs_v15_q${M}.jsonl --out $O/confirm_v15_A_q${M}.jsonl
step B $PY scripts/57_rescue_matrix_v3.py $C --answer-basis none --layers 26-35 --conditions M0,M1 --pairs-out $O/pairs_v15_q${M}_late.jsonl --out $O/confirm_v15_B_q${M}.jsonl
step C $PY scripts/75_persistence_mechanism.py $C --layers 6-7 --mid 22 --conditions M0,M1,KVwin,KVgap,KVwinLo,KVwinHi,KVwinK,KVwinV --out $O/confirm_v15_C_q${M}.jsonl
$PY scripts/100_confirm_v15.py q${M} > $O/confirm_v15_analysis_q${M}.txt 2>&1
log "queue complete"
