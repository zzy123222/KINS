#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
source scripts/_guard.sh
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
M=$1; LOG=logs/q3mech_q${M}.log; CFG=configs/confirm_c_qwen3_${M}b.yaml
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
if [ "$M" = 8 ]; then GPU=24000; GPU_GEN=28000; RAM=24; SEEDS="103 104 105 106"; else GPU=14000; GPU_GEN=18000; RAM=14; SEEDS="103 104"; fi
step() { name=$1; gpu=$2; shift 2
  for a in $(seq 1 6); do
    wait_resources $gpu $RAM; log "START $name (attempt $a; $(gpu_choice); RAM avail $(mem_avail_gb) GB)"
    "$@" >> logs/q3mech_q${M}_$name.out 2>&1 && { log "DONE $name"; return 0; }
    log "FAIL $name; retry"; sleep $((150 + RANDOM % 90))
  done; log "GIVE UP $name"; return 1; }
TRC=results/behavioral/confirm_c_q${M}_trajs.jsonl; ATC=results/prefix_sufficiency/confirm_c_q${M}_native.jsonl
B="--config $CFG --trajectories $TRC --prefix-atlas $ATC --k 4 --gap 32 --max-pairs 80 --resume"
step scan_M0 $GPU $PY scripts/75_persistence_mechanism.py $B --layers 14-15 --conditions M0 --out results/interventions/q3scan_q${M}_M0.jsonl
for L in 6-7 10-11 14-15 16-17 18-19 22-23 26-35 10-35; do
  step scan_$L $GPU $PY scripts/75_persistence_mechanism.py $B --layers $L --conditions M1 --out results/interventions/q3scan_q${M}_L$L.jsonl
done
log "scan complete"
sed -e '/^  seeds:/,/^  - 102/d' $CFG > configs/confirm_f_qwen3_${M}b_extra.yaml
{ echo "  seeds:"; for s in $SEEDS; do echo "  - $s"; done; } > /tmp/q3seeds_$M.txt
sed -i "/^  do_sample: true/r /tmp/q3seeds_$M.txt" configs/confirm_f_qwen3_${M}b_extra.yaml
TRX=results/behavioral/confirm_f_q${M}_extra_trajs.jsonl
step gen_extra $GPU_GEN $PY scripts/02b_generate_batched.py --config configs/confirm_f_qwen3_${M}b_extra.yaml --problems data/processed/confirm_f_math_qwen3_problems.jsonl \
  --base-seed 5000 --out $TRX --resume || exit 1
TRF=results/behavioral/confirm_f_q${M}_all_trajs.jsonl
cat results/behavioral/confirm_f_q${M}_trajs.jsonl $TRX > $TRF
log "Confirm-F trajectories: $(wc -l < $TRF)"
$PY scripts/78_v4_candidates.py --trajectories $TRF --out-prefix results/behavioral/confirm_f_q${M}_cand --shards 1 --max-cand 300 >> $LOG 2>&1
step atlas $GPU $PY scripts/03_build_prefix_atlas.py --config $CFG --trajectories results/behavioral/confirm_f_q${M}_cand_shard0.jsonl --cue native \
  --rollout-mode cached --densify-gray --resume --out results/prefix_sufficiency/confirm_f_q${M}_native.jsonl || exit 1
log "stage 1 complete"
