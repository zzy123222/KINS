#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
source scripts/_guard.sh
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
Q=$1; LOG=logs/v17_$Q.log; O=results/interventions
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
if [ "$Q" = A ]; then
  JOBS="r7:configs/confirm_c_7b.yaml:results/behavioral/confirm_c_7b_trajs.jsonl:22000:20 r15:configs/confirm_c_1p5b.yaml:results/behavioral/confirm_c_1p5b_trajs.jsonl:10000:8"
else
  JOBS="q8:configs/confirm_c_qwen3_8b.yaml:results/behavioral/confirm_c_q8_trajs.jsonl:26000:24 q4:configs/confirm_c_qwen3_4b.yaml:results/behavioral/confirm_c_q4_trajs.jsonl:15000:14"
fi
for j in $JOBS; do
  IFS=: read M CFG TR GPU RAM <<< "$j"
  for a in $(seq 1 6); do
    wait_resources $GPU $RAM; log "START $M (attempt $a; $(gpu_choice); RAM avail $(mem_avail_gb) GB)"
    $PY scripts/104_commit_decoding.py --config $CFG --trajectories $TR --n 120 --step 512 --k 4 --tau 3 --k-cont 2 --free-steps 1024 --resume --out $O/confirm_v17_commit_$M.jsonl \
      >> logs/v17_$M.out 2>&1 && { log "DONE $M"; break; }
    log "FAIL $M; retry"; sleep $((150 + RANDOM % 90))
  done
  $PY scripts/105_confirm_v17.py $O/confirm_v17_commit_$M.jsonl > $O/confirm_v17_analysis_$M.txt 2>&1
done
log "queue complete"
