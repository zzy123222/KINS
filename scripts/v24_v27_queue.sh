#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
source scripts/_guard.sh
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
Q=$1; LOG=logs/v24_$Q.log; O=results/interventions; B=results/behavioral; P=results/prefix_sufficiency
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
step() { name=$1; gpu=$2; ram=$3; shift 3
  for a in $(seq 1 6); do
    wait_resources $gpu $ram; log "START $name (attempt $a; $(gpu_choice); RAM avail $(mem_avail_gb) GB)"
    "$@" >> logs/v24_${Q}_$name.out 2>&1 && { log "DONE $name"; return 0; }
    log "FAIL $name; retry"; sleep $((150 + RANDOM % 90))
  done; log "GIVE UP $name"; return 1; }
log "waiting for v22/v23 queue $Q"
until grep -q "queue complete" logs/v22_$Q.log 2>/dev/null; do sleep 600; done
log "v22/v23 queue $Q finished; starting"
gpqa() {
  M=$1; CFG=configs/gpqa_qwen3_${M}b.yaml; TR=$B/gpqa_q${M}_trajs.jsonl; G=$([ $M = 8 ] && echo 28000 || echo 20000)
  step gpqa_gen_q$M $G 24 $PY scripts/02b_generate_batched.py --config $CFG --problems data/processed/gpqa_diamond_problems.jsonl --out $TR --resume || return 1
  step gpqa_maskall_q$M $G 24 $PY scripts/84_answer_mask_necessity.py --config $CFG --trajectories $TR --anchor last --mask-all --max-n 150 --resume \
    --out $O/confirm_v24_maskall_gpqa_q$M.jsonl
  step gpqa_self_q$M $G 24 $PY scripts/108_self_commit.py --config $CFG --trajectories $TR --n 198 --resume --out $O/confirm_v24_self_gpqa_q$M.jsonl
}
baselines() {
  M=$1; CFG=configs/confirm_c_qwen3_${M}b.yaml; G=$([ $M = 8 ] && echo 26000 || echo 18000)
  for meth in trace dtsr; do
    step v27_${meth}_math_q$M $G 20 $PY scripts/113_deer_baseline.py --method $meth --config $CFG --trajectories $B/confirm_f_q${M}_trajs.jsonl \
      --v18 $O/confirm_v18_self_q$M.jsonl --resume --out $O/confirm_v27_${meth}_math_q$M.jsonl
    step v27_${meth}_gsm8k_q$M $G 20 $PY scripts/113_deer_baseline.py --method $meth --config $CFG --trajectories $B/confirm_g_q${M}_trajs.jsonl \
      --v18 $O/confirm_v21_self_g_q$M.jsonl --resume --out $O/confirm_v27_${meth}_gsm8k_q$M.jsonl
  done
}
if [ "$Q" = A ]; then
  gpqa 8
  baselines 8
  TRX=$B/confirm_f_q8_extra2_trajs.jsonl
  step v26_gen 28000 24 $PY scripts/02b_generate_batched.py --config configs/confirm_f_qwen3_8b_extra2.yaml \
    --problems data/processed/confirm_f_math_qwen3_problems.jsonl --base-seed 7000 --out $TRX --resume || exit 1
  TRF=$B/confirm_f_q8_v26_trajs.jsonl; cat $B/confirm_f_q8_all_trajs.jsonl $TRX > $TRF
  $PY scripts/78_v4_candidates.py --trajectories $TRX --out-prefix $B/confirm_f_q8_v26cand --shards 1 --max-cand 300 >> $LOG 2>&1
  step v26_atlas 28000 24 $PY scripts/03_build_prefix_atlas.py --config configs/confirm_f_qwen3_8b_extra2.yaml --trajectories $B/confirm_f_q8_v26cand_shard0.jsonl \
    --cue native --rollout-mode cached --densify-gray --resume --out $P/confirm_f_q8_v26_native.jsonl || exit 1
  AT=$P/confirm_f_q8_v26all_native.jsonl; cat $P/confirm_f_q8_native.jsonl $P/confirm_f_q8_v26_native.jsonl > $AT
  C="--config configs/confirm_c_qwen3_8b.yaml --trajectories $TRF --prefix-atlas $AT --k 8 --gap 32 --max-pairs 150 --resume"
  step v26_A 28000 24 $PY scripts/57_rescue_matrix_v3.py $C --answer-basis none --layers 6-7 --conditions M0,M1,C1,C4 --pairs-out $O/pairs_v26_q8.jsonl --out $O/confirm_v26_A_q8.jsonl
  step v26_B 28000 24 $PY scripts/57_rescue_matrix_v3.py $C --answer-basis none --layers 26-35 --conditions M0,M1 --pairs-out $O/pairs_v26_q8_late.jsonl --out $O/confirm_v26_B_q8.jsonl
  step v26_C 28000 24 $PY scripts/75_persistence_mechanism.py $C --layers 6-7 --mid 22 --conditions M0,M1,KVwin,KVgap,KVwinLo,KVwinHi,KVwinK,KVwinV --out $O/confirm_v26_C_q8.jsonl
else
  CFG=configs/confirm_c_llama8b.yaml; TR=$B/confirm_c_l8_trajs.jsonl
  step v25_gen 26000 24 $PY scripts/02b_generate_batched.py --config $CFG --problems data/processed/confirm_c_problems.jsonl --out $TR --resume || exit 1
  $PY scripts/78_v4_candidates.py --trajectories $TR --out-prefix $B/confirm_c_l8_cand --shards 1 --max-cand 300 >> $LOG 2>&1
  step v25_atlas 26000 24 $PY scripts/03_build_prefix_atlas.py --config $CFG --trajectories $B/confirm_c_l8_cand_shard0.jsonl --cue native \
    --rollout-mode cached --densify-gray --resume --out $P/confirm_c_l8_native.jsonl || exit 1
  C="--config $CFG --trajectories $TR --prefix-atlas $P/confirm_c_l8_native.jsonl --k 8 --free-steps 512"
  step v25_insert 26000 24 $PY scripts/92_answer_insertion.py $C --max-n 100 --resume --out $O/confirm_v25_insert_l8.jsonl
  step v25_tmpl 26000 24 $PY scripts/92_answer_insertion.py $C --templates --max-n 100 --resume --out $O/confirm_v25_tmpl_l8.jsonl
  step v25_commit 26000 24 $PY scripts/92_answer_insertion.py $C --commit-set --max-n 100 --resume --out $O/confirm_v25_commit_l8.jsonl
  step v25_maskall 26000 24 $PY scripts/84_answer_mask_necessity.py --config $CFG --trajectories $TR --anchor last --mask-all --max-n 150 --resume \
    --out $O/confirm_v25_maskall_l8.jsonl
  gpqa 4
  baselines 4
  $PY scripts/78_v4_candidates.py --trajectories $B/gpqa_q4_trajs.jsonl --out-prefix $B/gpqa_q4_cand --shards 1 --max-cand 300 >> $LOG 2>&1
  step v24C_atlas 20000 24 $PY scripts/03_build_prefix_atlas.py --config configs/gpqa_qwen3_4b.yaml --trajectories $B/gpqa_q4_cand_shard0.jsonl --cue native \
    --rollout-mode cached --densify-gray --resume --out $P/gpqa_q4_native.jsonl
  step v24C_insert 20000 24 $PY scripts/92_answer_insertion.py --config configs/gpqa_qwen3_4b.yaml --trajectories $B/gpqa_q4_trajs.jsonl \
    --prefix-atlas $P/gpqa_q4_native.jsonl --k 8 --free-steps 512 --max-n 100 --resume --out $O/confirm_v24_insert_gpqa_q4.jsonl
fi
$PY scripts/134_confirm_v24_v27.py > results/meta/revision/v24_v27_analysis_$Q.txt 2>&1
log "queue complete"
