#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
PY=/home/zzy/miniconda3/envs/llm_mech/bin/python
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
CUE=$1
TR=results/behavioral/confirm_b_trajs.jsonl
if [ "$CUE" = nl ]; then DD=artifacts/activations/distill_confirmB_nl; BD=artifacts/activations/base_on_distill_nl; AT=results/prefix_sufficiency/confirm_b_nl.jsonl; CUEARG=nl
elif [ "$CUE" = native ]; then DD=artifacts/activations/confirm_b; BD=artifacts/activations/base_on_distill_native; AT=results/prefix_sufficiency/confirm_b_native.jsonl; CUEARG=native
else DD=artifacts/activations/discovery_a; BD=artifacts/activations/base_on_distill_discA; AT=results/prefix_sufficiency/discovery_a_native.jsonl; TR=results/behavioral/discovery_a_trajs.jsonl; CUEARG=native; fi
OUT=results/probes_paper3/grid_$CUE; mkdir -p $OUT
jobs_file=$(mktemp)
for tau in 0.5 0.75; do for comp in all completed; do for nb in 3 5 10; do for fs in 0 1 2; do for C in 0.1; do
  flag=""; [ $comp = completed ] && flag="--completed-only"
  echo "$PY scripts/68_rewiring.py --cue $CUEARG --trajectories $TR --distill-dir $DD --base-dir $BD --atlas $AT --tau $tau $flag --n-bands $nb --fold-seed $fs --C $C --layers 8,12,16,19,22 --boot 100 --out $OUT/r_tau${tau}_${comp}_b${nb}_f${fs}_C${C}.csv > $OUT/log_tau${tau}_${comp}_b${nb}_f${fs}_C${C}.txt 2>&1" >> $jobs_file
done; done; done; done; done
for C in 0.01 1.0; do for comp in all completed; do flag=""; [ $comp = completed ] && flag="--completed-only"
  echo "$PY scripts/68_rewiring.py --cue $CUEARG --trajectories $TR --distill-dir $DD --base-dir $BD --atlas $AT --tau 0.5 $flag --n-bands 5 --fold-seed 0 --C $C --layers 8,12,16,19,22 --boot 100 --out $OUT/r_tau0.5_${comp}_b5_f0_C${C}.csv > $OUT/log_tau0.5_${comp}_b5_f0_C${C}.txt 2>&1" >> $jobs_file
done; done
wc -l $jobs_file
cat $jobs_file | xargs -P 18 -I{} bash -c "{}"
echo grid_done
