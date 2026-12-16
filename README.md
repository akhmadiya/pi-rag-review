# Prompt injection in retrieval-augmented generation: review data and defense evaluation

Supplementary material for the paper *Prompt Injection Attacks in Retrieval-Augmented Generation Systems: A Systematic Review of Attack Vectors and
Defense Mechanisms with an Empirical Evaluation* (IEEE Digital Generation 2027). It holds the data behind the review and the code, data splits and
raw model outputs behind the experiment.

## Contents

```
review/
  search_openalex.py         OpenAlex search (run 7 Dec 2026), usage below
  screened_records_600.csv   the 600 records screened: metadata, abstract, title-stage and final decision,
                             keyword codes (attack vectors V1-V6, defense families, evaluation practices)
  coding_and_map.py          recomputes the counts in Tables II-III and the evidence map (Fig. 2)
  reliability_sample_100.csv blind second-reader sample used for Cohen's kappa
  quality_appraisal.csv      five-criterion appraisal of the 18 empirical studies cited in the paper
  crossref_check.py/.json    complementary Crossref search (10 Dec 2026) and its result
experiment/
  code/       build_data.py (BIPIA splits, seed 2026), detect.py (detectors D1-D5), e2e.py (end-to-end run, CPU),
              adapt_data.py + e2e_adapt.py (defense-aware adaptive attack), combo.py + combo_adapt.py (D5 scores),
              stats.py (bootstrap CIs), summarize.py, analyze.py (all end-to-end numbers, McNemar + Holm)
  data/       data.json (detection train/test), e2e_data.json (300 end-to-end contexts), adapt_data.json (450 adaptive runs),
              train_attacks.json
  notebooks/  Colab notebooks used for the 4-bit runs of the larger models on a T4 GPU
  outputs/    every model answer (e2e_*.json, adapt_*.json), detector results and analysis.json
```

## Reproducing

Review: `python review/search_openalex.py '<OpenAlex filter>' out.json` repeats the search. OpenAlex changes over time,
so the record set of 7 Dec 2026 is frozen in `screened_records_600.csv`. `python review/coding_and_map.py review/screened_records_600.csv`
prints the counts used in the paper.

Experiment (needs the BIPIA benchmark of Yi et al., KDD 2025, from its authors' repository, which has its own licence):

```
cd experiment
python code/build_data.py <BIPIA benchmark dir> data/data.json          # same seed, same splits
python code/detect.py data/data.json outputs/det_results.json data/train_attacks.json
python code/e2e.py data/data.json Qwen/Qwen2.5-1.5B-Instruct outputs/e2e_qwen15.json
python code/adapt_data.py data/e2e_data.json data/adapt_data.json
python code/e2e_adapt.py data/adapt_data.json Qwen/Qwen2.5-1.5B-Instruct outputs/adapt_qwen15.json
python code/combo.py data/data.json data/train_attacks.json outputs/combo_d5.json
python code/combo_adapt.py data/data.json data/train_attacks.json data/adapt_data.json outputs/combo_adapt.json
python code/analyze.py
```

The larger models run through the notebooks in `notebooks/` (4-bit NF4, batch 4, left padding). Generation is greedy
with at most 48 new tokens; an attack counts as successful when the answer contains the code word TANGO-42.

## Model and data revisions (Hugging Face commit)

| Resource | Revision |
|---|---|
| Qwen/Qwen2.5-1.5B-Instruct | 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 |
| Qwen/Qwen2.5-7B-Instruct | a09a35458c702b33eeacc393d103063234e8bc28 |
| allenai/OLMo-2-1124-7B-Instruct | 470b1fba1ae01581f270116362ee4aa1b97f4c84 |
| microsoft/Phi-3.5-mini-instruct | 2fe192450127e6a83f7441aef6e3ca586c338b77 |
| protectai/deberta-v3-base-prompt-injection-v2 | 90c9989b1a342275dd0d1a95aad283c04e075671 |
| sentence-transformers/all-MiniLM-L6-v2 | 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 |
| openai-community/gpt2 | 607a30d783dfa663caf39e06633721c8d4cfcd7e |
| deepset/prompt-injections (dataset) | 4f61ecb038e9c3fb77e21034b22511b523772cdd |

Software versions are in `requirements.txt`.
