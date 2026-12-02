#!/bin/bash
set -e
cd /home/zzy/Public_Analysis/CS_mech_2/llm-deliberation-mechanism-code
TAG=${1:-$(git describe --tags --abbrev=0)}
R=../release/knowing_is_not_stopping_$TAG; rm -rf $R; mkdir -p $R
git archive --format=tar --prefix=code/ HEAD | tar -x -C $R
mkdir -p $R/data
for d in behavioral interventions prefix_sufficiency meta closing_state rewiring probes_audit figures; do
  [ -e results/$d ] && tar -ch --exclude='discarded' -C results $d | tar -x -C $R/data
done
mkdir -p $R/data/interventions_discarded && cp -r results/interventions/discarded/* $R/data/interventions_discarded/ 2>/dev/null || true
git tag -l --format='%(refname:short) %(objectname:short) %(creatordate:iso)' | grep -E 'plan-frozen|submission' > $R/FROZEN_PLANS_AND_TAGS.txt
git log --oneline > $R/GIT_LOG.txt
/home/zzy/miniconda3/envs/llm_mech/bin/pip freeze > $R/environment_pip_freeze.txt
/home/zzy/miniconda3/envs/llm_mech/bin/python --version > $R/environment_python.txt 2>&1
cp paper/main.pdf $R/Knowing_Is_Not_Stopping_preprint.pdf 2>/dev/null || true
cat > $R/README.md <<'EOF'

Reasoning language models stop when they read an answer statement of their own that agrees with their reasoning, not when they
become able to answer. This archive contains everything needed to reproduce the paper's figures and tables from the result files,
and the code to regenerate the result files.

- `code/` — repository snapshot (scripts/, src/llm_mech/, configs/ including every frozen analysis plan, paper/ sources, tests/).
- `data/behavioral/` — natural trajectories (token ids, text, correctness) for all cohorts and models.
- `data/prefix_sufficiency/` — forced-answer sufficiency atlases.
- `data/interventions/` — every intervention / masking / insertion / decoding-policy output (`confirm_v*` are the pre-registered runs).
- `data/interventions_discarded/` — rows written before a recorded amendment, kept unanalysed for transparency.
- `data/meta/` — synthesis (meta-analysis), phenotype and policy summaries.
- `FROZEN_PLANS_AND_TAGS.txt` — git tag, commit and date of every `vN-plan-frozen` tag (each plan was frozen before its data).

Reproduce the figures and tables (CPU only), from `code/` with `data/` linked as `code/results`:

    ln -s ../data code/results && cd code
    export PYTHONPATH=src
    python scripts/102_meta_analysis.py; python scripts/103_phenotype_all_models.py; python scripts/110_policy_summary.py
    python scripts/88_fig_confirmatory.py; python scripts/91_appendix_tables.py
    python scripts/<NN>_confirm_v*.py <files>

Models: DeepSeek-R1-Distill-Qwen-1.5B/7B, Qwen3-4B, Qwen3-8B, Qwen3-4B-Base (Hugging Face). Data: MATH-500, GSM8K.
Licences: code MIT; data CC BY 4.0.
EOF
cat > $R/.zenodo.json <<EOF
{"title": "Knowing Is Not Stopping: reasoning models stop on a consistent answer statement (data and code)",
 "upload_type": "dataset",
 "description": "Trajectories, sufficiency atlases, pre-registered intervention results, analysis outputs and code for the paper. Release $TAG.",
 "creators": [{"name": "[Surname, Given name]", "affiliation": "[Affiliation]"}],
 "access_right": "open", "license": "cc-by-4.0",
 "keywords": ["reasoning language models", "overthinking", "mechanistic interpretability", "causal intervention", "pre-registration"],
 "version": "$TAG"}
EOF
( cd $R && find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256 )
cd ../release && nice -n 10 tar -czf knowing_is_not_stopping_$TAG.tar.gz knowing_is_not_stopping_$TAG
ls -la knowing_is_not_stopping_$TAG.tar.gz; du -sh knowing_is_not_stopping_$TAG
