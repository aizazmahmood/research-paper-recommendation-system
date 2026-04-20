# Recommender System Dissertation Artefact

This repository contains the practical implementation for the dissertation **"Design and Evaluation of a Personalised Research Publication Recommendation System Using Machine Learning."**

The scope is locked by [AGENTS.md](AGENTS.md). This repository is an academic research artefact, not a production SaaS application.

## Current Phase

The repository is currently focused on **frozen temporal evaluation, all four locked-scope recommenders, and final dissertation-ready result packaging**:

- OpenAlex connection and environment handling
- topic-led corpus discovery
- locked dissertation corpus policy and corpus download
- small dissertation-seed acquisition
- larger experimental corpus build
- preprocessing and eligibility filtering
- author-history proxy preparation foundations
- raw-data preservation
- stable preview normalization
- schema inspection, corpus audit, and manual review outputs
- temporal evaluation split construction and freezing
- non-personalised popularity baseline
- TF-IDF personalised content baseline
- dense semantic baseline with a frozen pretrained encoder
- hybrid citation-aware reranker over dense first-stage retrieval
- first offline ranking metrics pipeline
- final result consolidation, figures, and chapter-support artifacts

## Locked Scope

The dissertation scope remains:

- OpenAlex as the primary data source
- Computer Science / AI / Machine Learning as the target corpus
- title and abstract as the primary text representation
- author-history proxy for user modelling
- four recommender systems and temporal Top-N evaluation across later phases

This phase does **not** implement the demo UI yet.

## Local Setup

1. Create a virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

2. Install the package and development tools:

```bash
pip install --upgrade pip
pip install -e ".[dev]"
```

3. Create a local environment file from the template:

```bash
cp .env.example .env
```

4. Edit `.env` and set placeholder values appropriately.

Notes:

- Never commit `.env`.
- Never paste or store real secrets in tracked files.
- `OPENALEX_API_KEY` is read from the environment only.

## Environment Variables

The project currently supports these settings:

- `OPENALEX_API_KEY`
- `OPENALEX_BASE_URL`
- `OPENALEX_MAILTO`
- `PROJECT_DATA_DIR`

Defaults are defined in [config.py](src/recommender_system/config.py).

## Initial Scripts

Run these from the repository root.

Check configuration loading and basic OpenAlex connectivity:

```bash
python scripts/check_openalex_connection.py
```

Discover relevant topic, field, and subfield ids before choosing the dissertation seed:

```bash
python scripts/discover_openalex_topics.py
```

Download a small topic-led dissertation seed using explicit OpenAlex filters:

```bash
python scripts/download_openalex_dissertation_seed.py
```

Download a larger corpus snapshot using the locked v1 dissertation policy:

```bash
python scripts/download_openalex_dissertation_corpus.py
```

Build a larger experimental corpus snapshot for downstream preprocessing:

```bash
python scripts/build_openalex_experimental_corpus.py
```

Download a smaller topic-led sample for quick inspection:

```bash
python scripts/download_openalex_sample.py
```

Inspect a saved raw sample quickly:

```bash
python scripts/inspect_raw_openalex_sample.py
```

Freeze the observed work schema into JSON and Markdown outputs:

```bash
python scripts/freeze_openalex_schema.py
```

Audit the downloaded dissertation corpus:

```bash
python scripts/audit_openalex_corpus.py
```

Create a manual review sample CSV:

```bash
python scripts/sample_openalex_records_for_manual_review.py
```

Preprocess the experimental corpus for later modelling:

```bash
python scripts/preprocess_openalex_corpus.py
```

Profile candidate author-history proxy users:

```bash
python scripts/profile_author_history_candidates.py
```

Build the temporal evaluation dataset:

```bash
python scripts/build_temporal_evaluation_dataset.py
```

Run the non-personalised popularity baseline on the frozen temporal dataset:

```bash
python scripts/run_popularity_baseline.py
```

Run the TF-IDF personalised baseline on the same frozen temporal dataset:

```bash
python scripts/run_tfidf_baseline.py
```

Run the dense semantic baseline on the same frozen temporal dataset:

```bash
python scripts/run_dense_baseline.py
```

Run the hybrid citation-aware reranker on the same frozen temporal dataset:

```bash
python scripts/run_hybrid_reranker.py
```

## Topic Discovery Workflow

The dissertation seed should no longer rely on deprecated Concepts as its main corpus selector.

Recommended workflow:

1. Run `python scripts/discover_openalex_topics.py`
2. Review `data/raw/openalex_topic_discovery.json`
3. Confirm which topic, field, or subfield ids best match the dissertation scope
4. Use those ids explicitly in `python scripts/download_openalex_dissertation_seed.py`

The discovery outputs preserve full OpenAlex ids exactly as returned by the API.
The downloader accepts those ids directly and converts them into the compact filter-key form required by `/works`.

The current repository defaults are intentionally conservative and topic-led:

- `primary_topic.field.id=https://openalex.org/fields/17`
- `primary_topic.subfield.id=https://openalex.org/subfields/1702`

This is now the locked dissertation corpus definition for v1.
The policy is documented in `docs/corpus_policy.md`.

## What To Review Before Preprocessing

Before moving to preprocessing, review:

- the locked v1 corpus policy in `docs/corpus_policy.md`
- the exact downloader metadata JSON for the corpus snapshot
- missingness for `title`, `display_name`, `abstract_inverted_index`, `authorships`, `topics`, and `primary_topic`
- whether the corpus is mostly English, non-retracted, non-paratext scholarly work
- whether the normalized preview has sensible `title_final` and reconstructed `abstract_text`
- whether the manual review sample is mostly on-scope Computer Science / AI / ML work

## Corpus Audit Workflow

Recommended workflow:

1. Run `python scripts/download_openalex_dissertation_corpus.py`
2. Review `data/raw/openalex_dissertation_corpus_v1_metadata.json`
3. Run `python scripts/audit_openalex_corpus.py`
4. Review the generated audit markdown and CSV tables if you need the intermediate corpus-audit evidence
5. Run `python scripts/sample_openalex_records_for_manual_review.py`
6. Review the manual sample CSV and record human labels

The default corpus downloader uses deterministic `cited_by_count:desc` ordering so the initial few-hundred-record snapshot is not silently restricted to only the most recent publication year.

## Experimental Corpus Workflow

Recommended workflow for the real experimental dataset:

1. Run `python scripts/build_openalex_experimental_corpus.py`
2. Review `data/interim/openalex_experimental_corpus_v1_metadata.json`
3. Run `python scripts/preprocess_openalex_corpus.py`
4. Review the generated preprocessing report if you need the intermediate preprocessing audit
5. Run `python scripts/profile_author_history_candidates.py`
6. Review the author proxy report and threshold tables
7. Run `python scripts/build_temporal_evaluation_dataset.py`
8. Review the frozen temporal evaluation report and split-instance CSV
9. Run `python scripts/run_popularity_baseline.py`
10. Run `python scripts/run_tfidf_baseline.py`
11. Run `python scripts/run_dense_baseline.py`
12. Run `python scripts/run_hybrid_reranker.py`
13. Review the four-model comparison, hybrid diagnostics, and qualitative inspection outputs

Working thresholds to proceed toward modelling:

- at least 1,000 records eligible for text-based modelling
- at least 50 candidate authors with >=3 eligible-text works across >=2 distinct years
- at least 20 candidate authors with >=5 eligible-text works across >=3 distinct years

If those thresholds are not met, expand the experimental corpus further before implementing recommenders.

Temporal evaluation defaults:

- minimum works per author: `3`
- minimum distinct years: `2`
- minimum training papers before heldout: `2`
- minimum valid in-corpus test references: `1`
- unseen-item recommendation is enabled by default, so training-history items are removed from both candidate counts and valid relevance sets
- final surviving instances exclude same-timestamp ambiguity at the author-history boundary
- future references are filtered out before the final relevance set is frozen

Further corpus expansion is justified if the temporal build yields too few split instances, if valid in-corpus relevance counts are mostly zero, or if strict temporal ordering leaves too few proxy users after thresholding.

Frozen temporal dataset outputs:

- `results/tables/openalex_temporal_eval_v1_frozen_proxy_user_summary.csv`
- `results/tables/openalex_temporal_eval_v1_frozen_instances.csv`
- `results/tables/openalex_temporal_eval_v1_frozen_threshold_exclusion_counts.csv`
- `results/tables/openalex_temporal_eval_v1_frozen_summary.json`
- `results/tables/openalex_temporal_eval_v1_frozen_report.md`

Popularity baseline outputs:

- `results/tables/openalex_popularity_baseline_v1_instance_metrics.csv`
- `results/tables/openalex_popularity_baseline_v1_summary.json`
- `results/tables/openalex_popularity_baseline_v1_report.md`

TF-IDF baseline outputs:

- `results/tables/openalex_tfidf_baseline_v1_instance_metrics.csv`
- `results/tables/openalex_tfidf_baseline_v1_summary.json`
- `results/tables/openalex_tfidf_baseline_v1_report.md`
- `results/tables/openalex_tfidf_baseline_v1_qualitative_examples.md`

TF-IDF temporal leakage precaution:

- candidate pools stay fixed from the frozen temporal split
- TF-IDF fitting uses only documents available up to each held-out cutoff
- the held-out paper is excluded from TF-IDF fitting, training history, and ranking

Dense baseline outputs:

- `data/processed/openalex_dense_baseline_v1_embeddings.npy`
- `data/processed/openalex_dense_baseline_v1_embedding_metadata.json`
- `results/tables/openalex_dense_baseline_v1_instance_metrics.csv`
- `results/tables/openalex_dense_baseline_v1_summary.json`
- `results/tables/openalex_dense_baseline_v1_report.md`
- `results/tables/openalex_dense_baseline_v1_qualitative_examples.md`

Why dense embeddings can be precomputed once:

- the encoder is frozen pretrained, so it is not fitted on the dissertation corpus
- temporal safety comes from the already frozen split, the user-profile construction, and the candidate-pool restriction
- this differs from TF-IDF, where the vocabulary and document statistics had to be fitted per temporally valid slice

Hybrid reranker outputs:

- `results/tables/openalex_hybrid_reranker_v1_instance_metrics.csv`
- `results/tables/openalex_hybrid_reranker_v1_summary.json`
- `results/tables/openalex_hybrid_reranker_v1_report.md`
- `results/tables/openalex_hybrid_reranker_v1_feature_diagnostics.csv`
- `results/tables/openalex_hybrid_reranker_v1_qualitative_examples.md`

Intermediate `model_comparison_v1` to `model_comparison_v3` tables were removed during cleanup because the final consolidated comparison now lives under `results/final/`.
Intermediate topic-discovery, schema-freeze, corpus-audit, and preprocessing tables may also be removed during cleanup because they can be regenerated from the scripts when needed.

Hybrid reranker design:

- dense semantic retrieval is the fixed first stage
- only the top `100` dense candidates are reranked by default
- fixed citation-aware signals are derived from the user's training papers only
- no held-out references, no future incoming citations, and no future co-citation signals are used
- the frozen split, candidate pools, relevance sets, and metric definitions stay unchanged

Why the citation-aware features are temporally safe:

- `history_reference_set` is built only from the proxy user's training papers
- candidate-side citation features use only candidate metadata already present in the frozen corpus and available before the held-out cutoff
- the held-out paper is never used for scoring, only for evaluation

Final results packaging workflow:

1. Run `python scripts/export_final_results_package.py`
2. Run `python scripts/analyze_per_instance_results.py`
3. Run `python scripts/generate_result_figures.py`
4. Review `results/final/` for the final tables, findings, limitations, and chapter-support outlines
5. Review `results/figures/figures_manifest.md` and the figure PNG files for dissertation-ready visuals

Key final packaging artifacts:

- `results/final/final_model_metrics.csv`
- `results/final/final_model_metrics.md`
- `results/final/final_results_package_summary.json`
- `results/final/per_instance_model_comparison.csv`
- `results/final/per_instance_win_loss_summary.csv`
- `results/final/final_findings_summary.md`
- `results/final/final_limitations_summary.md`
- `results/final/evaluation_protocol_summary.md`
- `results/final/chapter4_results_outline.md`
- `results/final/chapter5_discussion_outline.md`
- `results/figures/figure_1_model_comparison_all_metrics.png`
- `results/figures/figure_2_topk_precision_recall_ndcg.png`
- `results/figures/figure_3_per_instance_ndcg10_distribution.png`
- `results/figures/figure_4_model_win_counts.png`
- `results/figures/figure_5_hybrid_vs_dense_gain_distribution.png`
- `results/figures/figure_6_hybrid_feature_diagnostics.png`

The modelling phase is complete on the frozen split.
Further work should focus on dissertation writing, figure/table selection, and the lightweight demo UI rather than adding new recommenders.

Additional evidence-pack workflow:

1. Run `python scripts/generate_additional_evidence_pack.py`
2. Review extra figures under `results/figures/extra/`
3. Review appendix-ready tables under `results/final/extra/`
4. Use `results/final/evidence_expansion_manifest.md` to decide which artifacts belong in the main body, appendix, or viva backup slides

Key additional evidence-pack artifacts:

- `results/final/evidence_expansion_manifest.md`
- `results/final/extra/appendix_table_1_full_model_metrics.csv`
- `results/final/extra/appendix_table_10_hybrid_feature_diagnostics_expanded.csv`
- `results/final/extra/appendix_table_12_artifact_inventory.csv`
- `results/figures/extra/figure_11_metric_cdf_ndcg10.png`
- `results/figures/extra/figure_18_hybrid_vs_dense_scatter_ndcg10.png`
- `results/figures/extra/figure_25_hybrid_top10_promotions_histogram.png`
- `results/figures/extra/figure_35_significance_test_summary.png`

Writing-support artifacts:

- Writing-support drafts and guides are stored under `results/final/writing/`
- These files are grounded in the frozen experiment outputs already saved in `results/final/`, `results/final/extra/`, `results/figures/`, `results/figures/extra/`, and `results/tables/`
- They are intended to accelerate dissertation writing and viva preparation, not to replace final critical revision or approved literature integration

Current narrowing rule:

- keep the v1 policy as-is by default
- introduce a narrower topic whitelist only if manual review of 100 sampled records falls below 85% clearly relevant items or off-scope items exceed 15%

## Repository Layout

Key directories:

- `src/recommender_system/` for reusable project code
- `scripts/` for small operational utilities
- `data/raw/`, `data/interim/`, `data/processed/` for local datasets
- `results/tables/`, `results/figures/` for later experiment outputs
- `tests/` for lightweight automated checks

## Intentionally Not Implemented Yet

The following remain deliberately out of scope at the current final-evaluation stage:

- any new recommender models beyond the four locked-scope systems
- any change to the frozen temporal evaluation dataset or evaluation rules
- online/user-study evaluation
- production infrastructure or complex backend services
- the lightweight demo UI, which is the next practical step after results packaging
