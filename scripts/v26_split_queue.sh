#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
source scripts/_guard.sh
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=logs/v26_split.log; log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
B=results/behavioral; P=results/prefix_sufficiency; O=results/interventions; CFG=configs/confirm_f_qwen3_8b_extra2.yaml
CAND=$B/confirm_f_q8_v26cand_shard0.jsonl
head -n 195 $CAND > $B/confirm_f_q8_v26cand_a.jsonl; tail -n +196 $CAND > $B/confirm_f_q8_v26cand_b.jsonl
run() { name=$1; shift
  for a in 1 2 3; do
    wait_resources 26000 24; log "START $name (attempt $a; $(gpu_choice); RAM avail $(mem_avail_gb) GB)"
    "$@" >> logs/v26_split_$name.out 2>&1 && { log "DONE $name"; return 0; }
    log "FAIL $name; retry"; sleep 200
  done; log "GIVE UP $name"; return 1; }
run atlas_a $PY scripts/03_build_prefix_atlas.py --config $CFG --trajectories $B/confirm_f_q8_v26cand_a.jsonl --cue native --rollout-mode cached \
  --densify-gray --resume --out $P/confirm_f_q8_v26_native.jsonl & PA=$!
sleep 240
run atlas_b $PY scripts/03_build_prefix_atlas.py --config $CFG --trajectories $B/confirm_f_q8_v26cand_b.jsonl --cue native --rollout-mode cached \
  --densify-gray --resume --out $P/confirm_f_q8_v26b_native.jsonl & PB=$!
wait $PA; wait $PB
AT=$P/confirm_f_q8_v26all_native.jsonl; cat $P/confirm_f_q8_native.jsonl $P/confirm_f_q8_v26_native.jsonl $P/confirm_f_q8_v26b_native.jsonl > $AT
TRF=$B/confirm_f_q8_v26_trajs.jsonl
C="--config configs/confirm_c_qwen3_8b.yaml --trajectories $TRF --prefix-atlas $AT --k 8 --gap 32 --max-pairs 150 --resume"
( run v26_A $PY scripts/57_rescue_matrix_v3.py $C --answer-basis none --layers 6-7 --conditions M0,M1,C1,C4 --pairs-out $O/pairs_v26_q8.jsonl --out $O/confirm_v26_A_q8.jsonl
  run v26_B $PY scripts/57_rescue_matrix_v3.py $C --answer-basis none --layers 26-35 --conditions M0,M1 --pairs-out $O/pairs_v26_q8_late.jsonl --out $O/confirm_v26_B_q8.jsonl ) & PC=$!
sleep 300
run v26_C $PY scripts/75_persistence_mechanism.py $C --layers 6-7 --mid 22 --conditions M0,M1,KVwin,KVgap,KVwinLo,KVwinHi,KVwinK,KVwinV --out $O/confirm_v26_C_q8.jsonl & PD=$!
wait $PC; wait $PD
$PY scripts/100_confirm_v15.py $O/confirm_v26_A_q8.jsonl $O/confirm_v26_B_q8.jsonl $O/confirm_v26_C_q8.jsonl > results/meta/revision/v26_analysis.txt 2>&1
$PY scripts/134_confirm_v24_v27.py > results/meta/revision/v24_v27_analysis_final.txt 2>&1
log "queue complete"
