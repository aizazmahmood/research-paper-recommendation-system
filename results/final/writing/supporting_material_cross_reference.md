# Supporting Material Cross-Reference Guide

This guide maps the completed experiment artifacts to likely supporting-material sections for the dissertation, appendices, or supporting documentation beyond the main chapter narrative.

## Lifecycle And Tools Used

- `README.md`
  Purpose: high-level workflow, script order, and repository usage.
- `results/final/evaluation_protocol_summary.md`
  Purpose: concise recap of the frozen experimental protocol and leakage controls.
- `results/final/cleanup_summary.md`
  Purpose: notes on conservative repository cleanup and retained legacy artifacts.
- `results/final/extra/appendix_table_12_artifact_inventory.csv`
  Purpose: inventory of final artifacts and their purposes.

## Extensive Results Not Shown In The Main Body

- `results/final/extra/appendix_table_1_full_model_metrics.csv`
- `results/final/extra/appendix_table_3_per_instance_best_model_counts.csv`
- `results/final/extra/appendix_table_4_pairwise_win_tie_loss_ndcg10.csv`
- `results/final/extra/appendix_table_5_pairwise_win_tie_loss_mrr.csv`
- `results/final/per_instance_model_comparison.csv`
- `results/final/per_instance_win_loss_summary.csv`
- `results/final/per_instance_gain_summary.md`

These artifacts are suitable for appendix sections that need full numeric detail but would clutter the main chapter narrative.

## Critical Appraisal

- `results/final/final_limitations_summary.md`
- `results/final/writing/chapter5_discussion_draft.md`
- `results/final/extra/appendix_table_6_subgroup_performance_train_profile_bins.csv`
- `results/final/extra/appendix_table_7_subgroup_performance_relevance_bins.csv`
- `results/final/extra/appendix_table_8_subgroup_performance_candidate_bins.csv`
- `results/final/extra/appendix_table_9_subgroup_performance_heldout_year.csv`

These are the strongest sources for a balanced critical appraisal because they expose both the main gains and the places where the evidence is limited or mixed.

## Additional Literature / Context

- No approved repository reference-source file was identified in this pass.

If the dissertation requires explicit literature citations in the supporting material, those should be inserted later from the project's approved bibliography source rather than inferred or fabricated here.

## Qualitative Examples

- `results/tables/openalex_tfidf_baseline_v1_qualitative_examples.md`
- `results/tables/openalex_dense_baseline_v1_qualitative_examples.md`
- `results/tables/openalex_hybrid_reranker_v1_qualitative_examples.md`

These files are most useful for supporting material sections that discuss model behaviour on concrete instances or for viva preparation where specific recommendation examples may be requested.

## Appendix-Only Evidence

- `results/figures/extra/`
- `results/final/extra/`
- `results/final/evidence_expansion_manifest.md`

The evidence expansion pack is the natural home for appendix-only figures, subgroup breakdowns, and detailed pairwise evidence that would be excessive in the main chapter but valuable for examination or review.

## Results And Discussion Draft Support

- `results/final/writing/chapter4_results_draft.md`
- `results/final/writing/chapter5_discussion_draft.md`
- `results/final/writing/research_questions_to_findings_map.md`
- `results/final/writing/figure_table_insertion_guide.md`
- `results/final/writing/viva_talking_points.md`
- `results/final/writing/abstract_contribution_points.md`

These writing-support artifacts are the most direct bridge between the frozen experiment outputs and dissertation chapter drafting.
