#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
source scripts/_guard.sh
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=logs/v29.log; log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
B=results/behavioral; P=results/prefix_sufficiency; O=results/interventions; CFG=configs/confirm_f_llama8b.yaml
run() { name=$1; shift
  for a in 1 2 3; do
    wait_resources 24000 24; log "START $name (attempt $a; $(gpu_choice); RAM avail $(mem_avail_gb) GB)"
    "$@" >> logs/v29_$name.out 2>&1 && { log "DONE $name"; return 0; }
    log "FAIL $name; retry"; sleep 200
  done; log "GIVE UP $name"; return 1; }
PR=data/processed/confirm_f_math_qwen3_problems.jsonl
head -n 116 $PR > data/processed/confirm_f_half_a.jsonl; tail -n +117 $PR > data/processed/confirm_f_half_b.jsonl
run gen_a $PY scripts/02b_generate_batched.py --config $CFG --problems data/processed/confirm_f_half_a.jsonl --problems-per-batch 1 --out $B/confirm_f_l8_a_trajs.jsonl --resume & G1=$!
sleep 240
run gen_b $PY scripts/02b_generate_batched.py --config $CFG --problems data/processed/confirm_f_half_b.jsonl --problems-per-batch 1 --out $B/confirm_f_l8_b_trajs.jsonl --resume & G2=$!
wait $G1; wait $G2
TR=$B/confirm_f_l8_trajs.jsonl; cat $B/confirm_f_l8_a_trajs.jsonl $B/confirm_f_l8_b_trajs.jsonl > $TR
$PY scripts/78_v4_candidates.py --trajectories $TR --out-prefix $B/confirm_f_l8_cand --shards 2 --max-cand 300 >> $LOG 2>&1
run atlas_0 $PY scripts/03_build_prefix_atlas.py --config $CFG --trajectories $B/confirm_f_l8_cand_shard0.jsonl --cue native --rollout-mode cached \
  --densify-gray --resume --out $P/confirm_f_l8_s0_native.jsonl & A1=$!
sleep 240
run atlas_1 $PY scripts/03_build_prefix_atlas.py --config $CFG --trajectories $B/confirm_f_l8_cand_shard1.jsonl --cue native --rollout-mode cached \
  --densify-gray --resume --out $P/confirm_f_l8_s1_native.jsonl & A2=$!
wait $A1; wait $A2
AT=$P/confirm_f_l8_native.jsonl; cat $P/confirm_f_l8_s0_native.jsonl $P/confirm_f_l8_s1_native.jsonl > $AT
C="--config $CFG --trajectories $TR --prefix-atlas $AT --k 8 --gap 32 --max-pairs 150 --resume"
( run A $PY scripts/57_rescue_matrix_v3.py $C --answer-basis none --layers 6-7 --conditions M0,M1,C1,C4 --pairs-out $O/pairs_v29_l8.jsonl --out $O/confirm_v29_A_l8.jsonl
  run B $PY scripts/57_rescue_matrix_v3.py $C --answer-basis none --layers 20-31 --conditions M0,M1 --pairs-out $O/pairs_v29_l8_late.jsonl --out $O/confirm_v29_B_l8.jsonl ) & M1=$!
sleep 300
run C $PY scripts/75_persistence_mechanism.py $C --layers 6-7 --mid 16 --conditions M0,M1,KVwin,KVgap,KVwinLo,KVwinHi,KVwinK,KVwinV --out $O/confirm_v29_C_l8.jsonl & M2=$!
wait $M1; wait $M2
$PY scripts/100_confirm_v15.py l8 v29 > results/meta/revision/v29_analysis.txt 2>&1
log "queue complete"
