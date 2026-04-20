# Cleanup Summary

- Removed `scripts/__pycache__/` because it is generated Python bytecode and not needed for the final dissertation workflow.
- Removed `src/recommender_system/__pycache__/` because it is generated Python bytecode and not needed for the final dissertation workflow.
- Removed `tests/__pycache__/` because it is generated Python bytecode and not needed for the final dissertation workflow.

## Additional Result-Table Cleanup

- Removed `results/tables/model_comparison_v1.*`, `results/tables/model_comparison_v2.*`, and `results/tables/model_comparison_v3.*` because they are superseded by the final consolidated package in `results/final/`.
- Removed the non-frozen temporal split tables (`results/tables/openalex_temporal_eval_v1_instances.csv`, `results/tables/openalex_temporal_eval_v1_proxy_user_summary.csv`, `results/tables/openalex_temporal_eval_v1_report.md`, `results/tables/openalex_temporal_eval_v1_summary.json`, and `results/tables/openalex_temporal_eval_v1_threshold_counts.csv`) because the frozen temporal outputs are the definitive evaluation artifacts.
- Removed the `results/tables/openalex_dissertation_corpus_v1_cited_test_*` audit files because they were an obsolete exploratory cited-order test and are not part of the final dissertation workflow.
- Removed `results/tables/openalex_dissertation_corpus_v1_*`, `results/tables/openalex_experimental_corpus_v1_*`, `results/tables/openalex_topic_discovery.csv`, and `results/tables/openalex_work_schema_*` intermediate methodology tables because they are regenerable and not required by the frozen comparison or final writing package.

## Legacy Artifacts Kept Intentionally

- Kept the earlier baseline-specific qualitative reports because they still support model-behaviour discussion.
- Kept the four model source summaries, instance metrics, qualitative examples, and reports because the final package and evidence pack still trace back to those files.
- Kept the frozen temporal split artifacts because they are the definitive shared evaluation backbone.
- Kept the underlying raw and interim data files so the removed methodology-stage tables can still be regenerated if needed.
- Kept `.venv/` and `.hf_cache/` because they are local execution environments and caches used to regenerate the saved dense and final-results artifacts.
- Kept `src/recommender_system.egg-info/` because it is editable-install metadata for the local environment and not clearly safe to remove without disturbing that setup.
