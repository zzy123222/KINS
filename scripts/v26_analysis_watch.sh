#!/bin/bash
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
until grep -q "queue complete" logs/v26_split.log 2>/dev/null; do sleep 600; done
PYTHONPATH=src /home/zzy/miniconda3/envs/llm_mech/bin/python scripts/100_confirm_v15.py q8 v26 > results/meta/revision/v26_analysis.txt 2>&1
echo "[$(date '+%F %T')] v26 analysis written" >> logs/v26_split.log
