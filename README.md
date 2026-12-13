# KINS: Knowing Is Not Stopping

Code for the study "Knowing is not stopping: A causal study of answer-commitment signals in reasoning language models".

Reasoning language models can answer long before they stop thinking. This repository contains the code used to measure forced-answer sufficiency along natural reasoning trajectories, to intervene on the models' own trajectories (residual-state writing, key-value cache editing, attention masking and text insertion), to evaluate decoding rules derived from the results, and to run the pre-registered statistical analyses.

## Models and data

- DeepSeek-R1-Distill-Qwen-1.5B and 7B, DeepSeek-R1-Distill-Llama-8B, Qwen3-4B and Qwen3-8B (thinking mode), Qwen3-4B-Base
- MATH-500, GSM8K and GPQA-Diamond

## Data and results

All data and results of the study are in this repository:

- `data/processed/`: the MATH-500 and GSM8K problem sets of every cohort
- `results/behavioral/`: natural reasoning trajectories (`*_trajs.jsonl.gz`)
- `results/prefix_sufficiency/`: forced-answer sufficiency atlases
- `results/interventions/`: outputs of the pre-registered experiments (plans v4 to v31) and of the exploratory experiments reported in the paper; plan v30 (`confirm_v30_inskv_*`) combines committed-answer insertion with key-value replacement, plan v31 (`confirm_v31_strict_*`, `confirm_v31_loeq_*`) masks strictly detected answer statements against matched intermediate conclusions and repeats the key-value replacement in an equal-size block of layers
- `results/meta/`: synthesis tables (`meta_tests.csv`, `meta_claims.csv`) and the revision analyses (`revision/`), including the manual validation samples of the answer-marker rules (`marker_sample.jsonl`, `strict_sample.jsonl`) with their labels (`scripts/142_marker_validation.py`, `scripts/147_strict_metrics.py`) and the key-value cache audit (`kv_audit_r7.json`, `scripts/144_kv_audit.py`)
- `results/meta/revision/all_tests_index.csv`: index of the statistical tests (plan, hypothesis, model, dataset, endpoint, n, estimate, CI level and bounds, p, q, pre-registration status, membership of the 49-test synthesis, source file, frozen commit); `tables_C1_C8_long.csv`: the pre-registered test rows of plans v4-v16; `frozen_plans_index.csv`: every frozen plan file with its tag and commit
- `results/meta/revision/fig1b_units.csv`, `kv_localisation_shares.csv`, `synthesis_sample_size_sensitivity.csv`, `v20_base_counterfactual.csv`, `counterfactual_answer_check.csv` and `tables_C42_C45_long.csv`: statistical units of Fig. 1b, key-value localisation shares, sample-size sensitivity of the 49-test synthesis, base-model counterfactual contrasts of plan v20, the check that the counterfactual answer X+7 is always incorrect, and the test records of plans v24-v26 and v29 (`scripts/183_revision_source_tables.py`)
- `results/meta/revision/answer7_matched_subsets.csv`, `tost_90ci_v26_v29.csv` and `synthesis_test_sensitivity.csv`: committed-answer closure on the recipients of the answer+7 condition, 90% bootstrap intervals of the equivalence hypotheses of plans v26 and v29, and the 49-test synthesis under one-sided paired t-tests and studentized bootstrap tests (`scripts/184_rev26_analyses.py`); `policy_detector_validation.csv`: the self-statement commit trigger on the strict-rule validation sample (`scripts/187_policy_detector_validation.py`); `insertion_phrasings.csv`: the inserted sentences of the answer-insertion plans with their token counts (`scripts/192_insertion_phrasings.py`)
- `results/meta/revision/environment.csv`: model identifiers and snapshot revisions, closing-token identifiers, precision, attention implementation and software versions
- `results/probes_*`, `results/closing_state/`: probe and closing-state result tables

Figures are not stored; they are drawn from these files by the figure scripts in `scripts/`. Intermediate files (generation shards, candidate lists, intervention pair lists) are not stored either; they are rebuilt by the pipeline.

Large JSON-lines files are gzip-compressed. Decompress them before running the analysis scripts:

```bash
find results -name "*.jsonl.gz" -exec gunzip -k {} +
```

GPQA-Diamond questions and the GPQA reasoning trajectories are not included, following the dataset authors' request not to publish its examples in plain text; the GPQA intervention and decoding outputs, which contain no question text, are included, and the problem file can be rebuilt with `scripts/133_prepare_gpqa.py` from the public dataset.

## Layout

- `src/llm_mech/`: generation, answer verification, prefix sufficiency, continuation with state and cache interventions, statistics
- `scripts/`: numbered pipeline steps (generation, sufficiency atlases, interventions, decoding policies, confirmatory analyses, figures)
- `configs/`: model and experiment configurations, and the frozen analysis plans (`analysis_plan_v*.yaml`)
- `tests/`: unit tests

## Installation

```bash
conda env create -f environment.lock.yml
pip install -e .
```

or `pip install -r requirements.txt` with Python 3.10 or later.

## Typical pipeline

```bash
python scripts/02b_generate_batched.py --config configs/confirm_c_qwen3_4b.yaml --problems data/processed/confirm_c_problems.jsonl --out results/behavioral/confirm_c_q4_trajs.jsonl
python scripts/03_build_prefix_atlas.py --config configs/confirm_c_qwen3_4b.yaml --trajectories results/behavioral/confirm_c_q4_trajs.jsonl --cue native --out results/prefix_sufficiency/confirm_c_q4_native.jsonl
python scripts/92_answer_insertion.py --config configs/confirm_c_qwen3_4b.yaml --trajectories results/behavioral/confirm_c_q4_trajs.jsonl --prefix-atlas results/prefix_sufficiency/confirm_c_q4_native.jsonl --out results/interventions/insert_q4.jsonl
python scripts/94_confirm_v9.py results/interventions/insert_q4.jsonl
```

Each confirmatory experiment has a frozen plan in `configs/` and a matching analysis script in `scripts/`.

## Tests

```bash
pytest -q
```

## License

MIT
