#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
source scripts/_guard.sh
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
M=$1; LOG=logs/v21_q$M.log; O=results/interventions; CFG=configs/confirm_c_qwen3_${M}b.yaml
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
if [ "$M" = 8 ]; then G=26000; GG=28000; R=24; else G=15000; GG=18000; R=14; fi
step() { name=$1; gpu=$2; shift 2
  for a in $(seq 1 6); do
    wait_resources $gpu $R; log "START $name (attempt $a; $(gpu_choice); RAM avail $(mem_avail_gb) GB)"
    "$@" >> logs/v21_q${M}_$name.out 2>&1 && { log "DONE $name"; return 0; }
    log "FAIL $name; retry"; sleep $((150 + RANDOM % 90))
  done; log "GIVE UP $name"; return 1; }
if [ "$M" = 4 ]; then
  sed -e 's#Qwen/Qwen3-4B$#Qwen/Qwen3-4B-Base#' -e 's/experiment: confirm_c_qwen3_4b/experiment: confirm_c_qwen3_4b_base/' $CFG > configs/confirm_c_qwen3_4b_base.yaml
  B="--trajectories results/behavioral/confirm_c_q4_trajs.jsonl --prefix-atlas results/prefix_sufficiency/confirm_c_q4_native.jsonl --resume"
  step v20_thinking $G $PY scripts/114_base_insertion.py --config $CFG $B --out $O/confirm_v20_thinking_q4.jsonl
  step v20_base $G $PY scripts/114_base_insertion.py --config configs/confirm_c_qwen3_4b_base.yaml $B --out $O/confirm_v20_base_q4.jsonl
  $PY scripts/115_confirm_v20.py $O/confirm_v20_thinking_q4.jsonl $O/confirm_v20_base_q4.jsonl > $O/confirm_v20_analysis.txt 2>&1
fi
head -300 data/processed/confirm_e_gsm8k_problems.jsonl > data/processed/confirm_g_gsm8k_qwen3_problems.jsonl
sed -e '/^  seeds:/,/^  - 102/c\  seeds:\n  - 101' -e "s/experiment: confirm_c_qwen3_${M}b/experiment: confirm_g_qwen3_${M}b/" $CFG > configs/confirm_g_qwen3_${M}b.yaml
TRG=results/behavioral/confirm_g_q${M}_trajs.jsonl
step gen $GG $PY scripts/02b_generate_batched.py --config configs/confirm_g_qwen3_${M}b.yaml --problems data/processed/confirm_g_gsm8k_qwen3_problems.jsonl \
  --out $TRG --resume || exit 1
log "GSM8K trajectories: $(wc -l < $TRG)"
step v18g $G $PY scripts/108_self_commit.py --config $CFG --trajectories $TRG --n 300 --resume --out $O/confirm_v21_self_g_q$M.jsonl
$PY scripts/109_confirm_v18.py $O/confirm_v21_self_g_q$M.jsonl > $O/confirm_v21A_analysis_q$M.txt 2>&1
step v19g $G $PY scripts/111_budget_forcing.py --config $CFG --trajectories $TRG --v18 $O/confirm_v21_self_g_q$M.jsonl --resume --out $O/confirm_v21_budget_g_q$M.jsonl
$PY scripts/112_confirm_v19.py $O/confirm_v21_budget_g_q$M.jsonl > $O/confirm_v21B_analysis_q$M.txt 2>&1
step deer_g $G $PY scripts/113_deer_baseline.py --config $CFG --trajectories $TRG --v18 $O/confirm_v21_self_g_q$M.jsonl --resume --out $O/confirm_v21_deer_g_q$M.jsonl
step deer_m $G $PY scripts/113_deer_baseline.py --config $CFG --trajectories results/behavioral/confirm_f_q${M}_trajs.jsonl \
  --v18 $O/confirm_v18_self_q$M.jsonl --resume --out $O/confirm_v21_deer_m_q$M.jsonl
$PY scripts/116_confirm_v21.py $O/confirm_v21_deer_g_q$M.jsonl $O/confirm_v21_deer_m_q$M.jsonl > $O/confirm_v21C_analysis_q$M.txt 2>&1
log "queue complete"
