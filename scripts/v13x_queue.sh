#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
source scripts/_guard.sh
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
LOG=logs/v13x_$1.log
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
if [ "$1" = A ]; then JOBS="q8:configs/confirm_c_qwen3_8b.yaml:results/behavioral/confirm_c_q8_trajs.jsonl:24000:24 r7:configs/confirm_c_7b.yaml:results/behavioral/confirm_c_7b_trajs.jsonl:20000:20"
else JOBS="q4:configs/confirm_c_qwen3_4b.yaml:results/behavioral/confirm_c_q4_trajs.jsonl:14000:14 r15:configs/confirm_c_1p5b.yaml:results/behavioral/confirm_c_1p5b_trajs.jsonl:9000:8"; fi
for j in $JOBS; do
  IFS=: read M CFG TR GPU RAM <<< "$j"
  for a in $(seq 1 6); do
    wait_resources $GPU $RAM; log "START $M (attempt $a; $(gpu_choice); RAM avail $(mem_avail_gb) GB)"
    $PY scripts/84_answer_mask_necessity.py --config $CFG --trajectories $TR --anchor last --mask-all --max-n 120 --resume \
       --out results/interventions/v13x_maskall_$M.jsonl >> logs/v13x_$M.out 2>&1 && { log "DONE $M"; break; }
    log "FAIL $M; retry"; sleep $((150 + RANDOM % 90))
  done
done
log "queue complete"
