#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
source scripts/_guard.sh
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
Q=$1; LOG=logs/v16_$Q.log; O=results/interventions
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
step() { name=$1; gpu=$2; ram=$3; shift 3
  for a in $(seq 1 6); do
    wait_resources $gpu $ram; log "START $name (attempt $a; $(gpu_choice); RAM avail $(mem_avail_gb) GB)"
    "$@" >> logs/v16_${Q}_$name.out 2>&1 && { log "DONE $name"; return 0; }
    log "FAIL $name; retry"; sleep $((150 + RANDOM % 90))
  done; log "GIVE UP $name"; return 1; }
if [ "$Q" = cf ]; then
  for M in 4 8; do
    if [ $M = 8 ]; then G=24000; R=24; else G=14000; R=14; fi
    CFG=configs/confirm_c_qwen3_${M}b.yaml
    for S in c f; do
      if [ $S = c ]; then TR=results/behavioral/confirm_c_q${M}_trajs.jsonl; else TR=results/behavioral/confirm_f_q${M}_all_trajs.jsonl; fi
      step cf_q${M}_$S $G $R $PY scripts/80_counterfactual_answer_donor.py --config $CFG --trajectories $TR \
        --prefix-atlas results/prefix_sufficiency/confirm_${S}_q${M}_native.jsonl --layers 6-7 --gap 32 --k 8 --answer-steps 256 \
        --conditions M0,M1,MW,C1 --resume --out $O/confirm_v16_cf_q${M}_$S.jsonl
    done
    cat $O/confirm_v16_cf_q${M}_c.jsonl $O/confirm_v16_cf_q${M}_f.jsonl > $O/confirm_v16_cf_q${M}.jsonl
    $PY scripts/83_confirm_v5.py $O/confirm_v16_cf_q${M}.jsonl > $O/confirm_v16_analysis_q${M}.txt 2>&1
  done
else
  CFG=configs/confirm_c_qwen3_4b.yaml
  B="--config $CFG --trajectories results/behavioral/confirm_c_q4_trajs.jsonl --prefix-atlas results/prefix_sufficiency/confirm_c_q4_native.jsonl --k 4 --gap 32 --max-pairs 80 --resume"
  step loc_L6 14000 14 $PY scripts/75_persistence_mechanism.py $B --layers 6-6 --conditions M1 --out $O/q3loc_q4_L6.jsonl
  step loc_L7 14000 14 $PY scripts/75_persistence_mechanism.py $B --layers 7-7 --conditions M1 --out $O/q3loc_q4_L7.jsonl
  step loc_heads 14000 14 $PY scripts/75_persistence_mechanism.py $B --layers 6-7 --mid 22 --head-layers 7-21 \
    --conditions M0,KVwin,KVwinLo,KVwinH0,KVwinH1,KVwinH2,KVwinH3,KVwinH4,KVwinH5,KVwinH6,KVwinH7 --out $O/q3loc_q4_heads.jsonl
fi
log "queue complete"
