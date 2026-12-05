# ALIS: Adaptive Selection of LLM Knowledge Interfaces for User Modeling in Recommender Systems

Code, generated user-model artifacts, logs and result tables for

> Yunan Zhang¹, Jingjing Fan¹˒²\*, Yanxiao Liu¹. *ALIS: Adaptive Selection of LLM Knowledge Interfaces
> for User Modeling in Recommender Systems.* User Modeling and User-Adapted Interaction, 2026.
> DOI: [10.1007/s11257-026-09465-5](https://doi.org/10.1007/s11257-026-09465-5)
>
> ¹ Hebei University of Architecture, Zhangjiakou, 075000, Hebei, China  
> ² Hebei Key Laboratory of Smart City Perception and Intelligent Computing, Hebei University of Architecture, Zhangjiakou, 075000, Hebei, China

Archival Zenodo concept DOI (always resolves to the latest version): [10.5281/zenodo.24397741](https://doi.org/10.5281/zenodo.24397741) (`v1.0.0`: `10.5281/zenodo.24397742`; `v1.0.1` adds judge-reason redaction, removes validation-split target arrays, updates local config/script defaults, and adds the corresponding author's second affiliation).

ALIS decides, per domain and deployment preference, whether an LLM-derived user model is worth
paying for and through which interface: Direct LLM reranking, a cached LLM profile (Raw, Remove
repair, or evidence-governed repair, EGPR), or one of three free non-LLM rerankers (Content, BM25,
Dense). The experiments use MovieLens-1M, Yelp and Amazon Books.

## Contents

```
scripts/            experiment, analysis and data-preparation scripts
  amazon_upstream/  the two steps that build the Amazon Books split from the public review dump
src/temporal_popularity/   LightGCN/SASRec training, splits, evaluation (used by the scripts)
configs/formal/     base-recommender configurations (LightGCN, ML-1M and Yelp)
results/            all outputs used in the paper (see the mapping below)
  egpr_profile_repair/     profile, Direct and reranker runs, ALIS selection
  revision_r1/             per-user panels, selection stability, routing, claim audit, judge calibration
  llm_selective/           ML-1M Direct reranking run (2,000 users)
  frontier_check/          deepseek-v4-flash vs deepseek-v4-pro check (Section 8)
  tallrec_baseline/        LLaMA-7B + Alpaca-LoRA diagnostic logs and summary
  egpr_profile_repair_c1/  Kimi profile-generator diagnostic
  formal/                  base-recommender configs and manifests (checkpoints not included)
  stdout_tables/           printed output of the two scripts that write no files (Tables 9 and 14)
review_packages/    the two packages seen by the reviewers (repro_anon_alis_revision_r1.zip has
                    judge free-text `reason` fields redacted for public release)
```

Most experiment run directories contain `run_manifest.json` recording the model, sample sizes and
arguments of that run (the standalone strong-reranker directories have summary CSVs only, and the
Amazon Books profile manifest omits `prompt_variant`).

## Installation

The experiments ran with Python 3.12; the re-runs described below used Python 3.13.

```bash
pip install -r requirements.txt
```

Run all commands from the repository root. Scripts add `src/` and `scripts/` to the import path
themselves.

## Reproducing the paper from the released files

The following need neither raw data nor API access and run on a CPU. Each regenerates data tables
already in `results/` (Figs. 3–5 entries regenerate the underlying CSVs/data; manuscript PDFs are
part of the article source). Pass `--outdir <dir>` (and `--indir` where shown) to write to a
separate directory for comparison.

| Paper | Command | Output |
|---|---|---|
| Tables 3, 4; data for Figs. 3, 4 | `python scripts/run_adaptive_interface_selector.py` | `results/egpr_profile_repair/adaptive_interface_selector/` |
| Tables 5, 6, 15 | `python scripts/alis_revision_analysis.py --panel-dir results/revision_r1/panels --outdir <dir>` (about 30 min) | `results/revision_r1/analysis/` |
| Table 7 | `python scripts/alis_weight_reuse_sensitivity.py --panel-dir results/revision_r1/panels --outdir <dir>` | `results/revision_r1/analysis/weight_*.csv` |
| Table 12 | `python scripts/analyze_llm_claim_audit.py --indir results/revision_r1/claim_audit --outdir <dir>` | `results/revision_r1/claim_audit/` |
| Judge calibration (Section 6.4) | `python scripts/analyze_judge_calibration.py --indir results/revision_r1/judge_calibration --outdir <dir>` | `results/revision_r1/judge_calibration/` |
| Table 13 | `python scripts/finalize_rq5_table.py` | `results/egpr_profile_repair/rq5_table.tex` |

We re-ran these commands on a clean copy of this repository. The outputs match the released files
identically, except for the ℓ1-logistic router rows of Table 15 noted under
[Known differences](#known-differences). With the prepared ML-1M and Yelp data in `data/`,
`python scripts/predictive_alis.py` reproduces Table 14 (using the validation-selected
`lambda_c = 0.8` on Yelp when `candidates_lightgcn_val.npz` is absent).

## Where each result comes from

All paths below are relative to the repository root.

| Paper | Files |
|---|---|
| Table 1 (preference vectors) | `PREFERENCE_PROFILES` in `scripts/run_adaptive_interface_selector.py` |
| Table 2 (settings) | `configs/formal/`, `results/formal/*/seed42/config.json`, `run_manifest.json` in each run directory |
| Table 3, Fig. 3 data | `results/egpr_profile_repair/adaptive_interface_selector/alis_selected_interfaces.csv`, `results/egpr_profile_repair/adaptive_interface_selector/alis_sensitivity_grid.csv` |
| Table 4 | `results/egpr_profile_repair/adaptive_interface_selector/alis_sensitivity_grid.csv` |
| Table 5 | `results/revision_r1/analysis/oos_summary.csv`, `results/revision_r1/analysis/oos_raw.csv`, `results/revision_r1/analysis/bootstrap_selection.csv` |
| Table 6 | `results/revision_r1/analysis/paired_tests.csv` |
| Table 7 | `results/revision_r1/analysis/weight_reuse_horizon.csv` (also `results/revision_r1/analysis/weight_harm_disruption_sweep.csv`, `results/revision_r1/analysis/weight_pool_leave_one_out.csv`) |
| Table 8, Fig. 4 data | `results/egpr_profile_repair/adaptive_interface_selector/candidate_interface_metrics.csv`, assembled by `scripts/run_adaptive_interface_selector.py` from: ML-1M `results/egpr_profile_repair/ml1m_2000_fair_direct_candidates/fair_direct_candidate_summary.csv`, `results/egpr_profile_repair/ml1m_2000_fair_direct_candidates/rank_disruption/`, `results/egpr_profile_repair/ml1m_2000_fair_direct_candidates/reranking_baselines/` and `results/ml1m_2000_fair_direct_candidates/reranking_baselines_strong/`; Yelp `results/egpr_profile_repair/yelp_direct_vs_profile/yelp_1000_fair_confirmatory/` and `results/egpr_profile_repair/yelp_direct_vs_profile/reranking_baselines/`; Amazon Books `results/egpr_profile_repair/amazon_books_direct_vs_profile/amazon_books_1000_fair_confirmatory/`, `results/egpr_profile_repair/amazon_books_direct_vs_profile/reranking_baselines_1000_top100/` and `results/egpr_profile_repair/amazon_books_direct_vs_profile/reranking_baselines_strong/` |
| Table 9 | `scripts/compute_ci_ml1m.py`; printed output in `results/stdout_tables/compute_ci_ml1m_output.txt` |
| Table 10 | `profile_cost_trace.csv` in each profile run; `results/egpr_profile_repair/yelp_direct_vs_profile/direct_rerank_1000_top50/direct_rerank_cost_trace.csv` and `direct_rerank_1000_top100/direct_rerank_cost_trace.csv`; `results/egpr_profile_repair/amazon_books_direct_vs_profile/direct_rerank_1000_top100/direct_rerank_cost_trace.csv`; `results/llm_selective/ml1m_seed42_deepseek_2000_h20/cost_trace_lightgcn_original.csv` |
| Table 11 | `table1_profile_faithfulness.csv` in `results/egpr_profile_repair/ml1m_seed42_deepseek_2000_expressive5/`, `results/egpr_profile_repair/yelp_seed42_deepseek_1000_expressive5/`, and `results/egpr_profile_repair/amazon_books_seed42_deepseek_1000_expressive5/` |
| Table 12 | `results/revision_r1/claim_audit/stratum_profile.csv`, `results/revision_r1/claim_audit/agreement.csv`, `results/revision_r1/claim_audit/domain_summary.csv` |
| Section 6.5 (SASRec) | `results/egpr_profile_repair/ml1m_seed42_sasrec_deepseek_2000_expressive5/sasrec_profile_paired_stats.csv` |
| Table 13 | `results/egpr_profile_repair/rq5_table.tex`, built from ML-1M `results/egpr_profile_repair/ml1m_2000_fair_direct_candidates/reranking_baselines_{content_1000,deepseek_llmrank_1000,moonshot_llmrank_1000}/` and Books `results/egpr_profile_repair/amazon_books_direct_vs_profile/reranking_baselines_{1000_top100,llmrank_1000,moonshot_llmrank_1000}/` |
| Table 14, Fig. 5 data | `scripts/predictive_alis.py`; printed output in `results/stdout_tables/predictive_alis_output.txt` |
| Table 15 | `results/revision_r1/analysis/routing_nested_cv.csv`, `results/revision_r1/analysis/routing_hyperparameters.csv` |
| Section 8, stronger model | `results/frontier_check/frontier_summary.md`, `results/frontier_check/cache/` |
| Section 4 / 8, TALLRec diagnostic | `results/tallrec_baseline/` (archived logs and evaluation summary; the upstream TALLRec training driver is not bundled) |

## Generated user models

For each domain the profile runs contain

- `raw_profiles.jsonl`: the LLM-generated profile of each user, as a list of claims;
- `claim_support.jsonl`: each claim with its type, confidence, support count, support score,
  EGPR weight and status;
- `repaired_profiles.jsonl`: the profile after Remove repair and after EGPR (ML-1M and Yelp; on
  Amazon Books the repaired profiles are constructed directly from `claim_support.jsonl` during
  scoring);
- `table1_profile_faithfulness.csv` ... `table4_lambda_validation.csv`: run-level summaries.

Profile prompts are defined in the profile scripts (`scripts/run_egpr_profile_repair_pilot.py`,
`scripts/run_yelp_profile_rerank_pilot.py`, `scripts/run_amazon_books_profile_rerank_pilot.py`);
the Direct reranking prompt in `scripts/run_llm_selective_invocation_pilot.py` and the Direct
scripts; the claim-audit judge prompt in `scripts/run_llm_claim_audit.py`.

## What is not included

- **Raw user histories and the prepared splits** (`data/`). The datasets are redistributed only by
  their providers. Instructions to rebuild them are below.
- **`user_history.jsonl`** of the profile runs: the recent interactions shown to the profile
  generator, which are rows of the raw datasets. Re-generating raw LLM judgments with
  `scripts/run_llm_claim_audit.py` requires rebuilding those histories and API access, whereas
  offline aggregation (`scripts/analyze_llm_claim_audit.py`) runs directly on the released files.
- **The `supporting_items` field of `claim_support.jsonl`**: the history items matched to each
  claim. All other fields are released.
- **Validation-split candidate target files** (`candidates_lightgcn_val.npz` and the validation
  rows of `candidate_features.csv`): withheld so that at most one held-out test item per user is
  included in the released candidate arrays and per-user metric CSVs.
- **Free-text `reason` fields in judge JSONL outputs** (`results/revision_r1/claim_audit/judgments_*.jsonl`,
  `results/revision_r1/judge_calibration/judgments_*.jsonl`, and the corresponding files inside
  `review_packages/repro_anon_alis_revision_r1.zip`): redacted because model rationales can quote
  item titles from user histories or sentences from LLM-AggreFact. All labels and sensitivity flags
  required by the analysis scripts are retained.
- **LLM request caches** (`*_api_cache/`, `profile_api_cache/`): every cached prompt contains a
  user's history. `results/frontier_check/cache/` preserves only the final model rankings (with
  reasoning traces removed) from the 500-user check summarized in
  `results/frontier_check/frontier_summary.md`; re-executing `scripts/run_direct_pro_pilot.py`
  requires prepared history inputs and `DEEPSEEK_API_KEY` at startup.
- **Model checkpoints and embedding matrices** (LightGCN, SASRec, LoRA weights). They are learned
  from the user interactions and can be retrained with the commands below.
- **LLM-AggreFact claims and documents**: `results/revision_r1/judge_calibration/calibration_sample.csv`
  identifies each sampled claim by `<dataset>:<row of the test split>`; the benchmark is available
  from its authors (`lytang/LLM-AggreFact` on Hugging Face) under their access conditions. Running
  `scripts/run_judge_calibration.py` fetches it locally on demand without saving claim text or
  judge rationales to the output CSV/JSONL files.

## Rebuilding the data and re-running the experiments

Download the public datasets and place them as follows.

| Dataset | Files | Location |
|---|---|---|
| MovieLens-1M (GroupLens) | `ratings.dat`, `movies.dat` | `data/raw/ml-1m/` |
| Yelp Open Dataset | `yelp_academic_dataset_review.json`, `yelp_academic_dataset_business.json` | `data/raw/yelp/` |
| Amazon review data (2014), Books | `reviews_Books_5.json.gz`, `meta_Books.json.gz` | `data/raw/amazon-books/` |

```bash
# ML-1M: 10-core filtering and leave-one-out split, then item text
python scripts/run_ml1m_minipilot.py          # writes data/ml1m before its pilot training starts
python scripts/build_item_text.py ml1m

# Yelp
python scripts/run_yelp_day1_drift.py
python scripts/build_item_text.py yelp

# Amazon Books (the subset uses a fixed seed)
python scripts/amazon_upstream/preprocess_amazon.py --raw_dir data/raw/amazon-books --output_dir data/raw/amazon-books-processed
python scripts/amazon_upstream/create_amazon_subset.py --input data/raw/amazon-books-processed --output data/raw/amazon-books-subset
python scripts/prepare_amazon_books_subset.py

# Base recommenders (pass --overwrite to regenerate existing config.json files)
python scripts/prepare_formal_runs.py --overwrite
python scripts/run_formal_seed.py results/formal/ml1m/seed42/config.json
python scripts/run_formal_seed.py results/formal/yelp/seed42/config.json
python scripts/run_formal_sasrec_audit.py results/formal/ml1m/seed42/config.json --outdir results/formal/backbone_robustness/ml1m/seed42/sasrec
python scripts/train_amazon_books_lightgcn_candidates.py
```

We checked the ML-1M steps against the original server copy: starting from the GroupLens
`ml-1m.zip`, `mappings.json` and `item_text.jsonl` are byte-identical, and the split CSVs and
`all_events_log_observable.csv` are byte-identical after newline normalization. The Yelp and Amazon
Books steps could not be checked this way because we no longer hold those raw dumps. Yelp item text
covers the 20,106 item IDs in `configs/yelp_item_text_iids.txt` (which includes the 17,917 needed
item metadata IDs logged by the 1,000-user Yelp profile run); this is why the paper reports partial
text coverage for Yelp.

LLM runs call OpenAI-compatible chat APIs. Keys are read from environment variables
(`DEEPSEEK_API_KEY`, `MOONSHOT_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY`)—with optional
`--keyfile` support in the judge scripts—and are not stored in this repository. Run arguments are
recorded in `run_manifest.json` where present; `scripts/run_ml1m_confirmatory_2000.sh` and
`scripts/run_revision_r1.sh` chain the ML-1M runs and the revision analyses. LLM outputs vary
between calls and over time even at temperature 0, so re-generated profiles and rankings will
differ from the released ones; the released files are the ones the paper reports.

## Known differences

- **ML-1M BM25 and Dense in Tables 8 and 9.** These rows come from
  `results/ml1m_2000_fair_direct_candidates/reranking_baselines_strong/` (NDCG@20 0.0282 and 0.0319;
  Recall@20 0.0695 and 0.0750). The same rerankers were later re-run with per-user rankings for the
  revision (`results/revision_r1/ml1m_strong/`, NDCG@20 0.0284 and 0.0320; Recall@20 0.0700 and
  0.0760), which the released code reproduces in `results/stdout_tables/compute_ci_ml1m_output.txt`
  (BM25 vs. Base +3.55 [−1.06, +8.25] instead of +3.37 [−1.23, +8.06]; Dense vs. Base
  +7.18 [+2.66, +11.81] instead of +7.00 [+2.40, +11.70]; Dense vs. Direct +0.84 [−2.93, +4.68]
  instead of +0.66 [−3.08, +4.43], all ×10⁻³). No conclusion changes.
- **Aggregate vs. per-user panel inputs across Tables 3–7 and 15.** Tables 3 and 4 are computed
  from the aggregate summary CSVs by `scripts/run_adaptive_interface_selector.py`. Tables 5–7 and
  15 use the per-user panels in `results/revision_r1/panels/`; in `results/revision_r1/log_export_ml1m_yelp.txt`,
  ML-1M Dense was loaded from the fair-run `ranked_dense_top20.npy` (NDCG@20 0.0331) while BM25 came
  from `results/revision_r1/ml1m_strong/` (0.0284).
- **Table 10 cost-trace depth mapping.** In the accepted R1 manuscript, Yelp Direct's token/latency
  entries (2,313 tokens, 1.8 s) correspond to `direct_rerank_1000_top50/direct_rerank_cost_trace.csv`
  (mean 2,312.3 tokens, 1.71 s), while the USD/1k entry ($0.61) corresponds to
  `direct_rerank_1000_top100/direct_rerank_cost_trace.csv` (mean 4,067.8 tokens, 2.49 s, matching
  Table 8's top-100 depth; aligned at proof stage). The ML-1M Direct trace averages 2,063.8 tokens
  and 1.38 s (reported as 2,058 and 1.3 s in Table 10).
- **ℓ1-logistic router and Books fixed rounding in Table 15.** Re-running
  `scripts/alis_revision_analysis.py` under newer scikit-learn versions changes the ℓ1-logistic
  router rows across all three domains (by up to 0.7×10⁻³ NDCG@20 and 0.05 in paid-call rate),
  because the stochastic `saga` solver in `alis_revision_analysis.py` does not fix `random_state`
  and its convergence path varies across scikit-learn releases; all other routers reproduce
  identically. In `results/revision_r1/analysis/routing_nested_cv.csv`, the Books fold-wise fixed
  baseline is `0.0038448` (`3.84×10⁻³` at two decimals, shown as `3.85` in the R1 manuscript).
- **Server paths.** The experiments ran under `/root/temporal_popularity_pilot`; in this release the
  hard-coded root, config and raw-data paths point to the repository instead. The scripts are
  otherwise unchanged from the reviewed versions in `review_packages/`, except that
  `predictive_alis.py` and `run_adaptive_interface_selector.py` add BM25 and Dense, the two judge
  analysis scripts add an optional `--indir` flag, and `run_yelp_reranking_baselines.py` accepts
  uncompressed Yelp JSON files directly.

## Licence

Code: MIT (see `LICENSE`). Generated artifacts and results: CC BY 4.0. The artifacts are derived
from MovieLens-1M, the Amazon review data and the Yelp Open Dataset; their use is also subject to
those datasets' terms.

## Citation

See `CITATION.cff`.
