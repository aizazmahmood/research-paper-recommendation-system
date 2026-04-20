# Figure And Table Insertion Guide

This guide is intended to help with Chapter 4 assembly. It recommends which figures and tables should appear in the main dissertation body and which should be moved to the appendix, together with a suggested insertion order and a one-sentence caption intent for each item.

## Main Body Figures

| Recommended Order | Artifact | Why It Belongs In The Main Body | Suggested Caption Intent |
| --- | --- | --- | --- |
| 1 | `results/figures/extra/figure_30_instance_count_flow.png` | Gives a compact recap of the experimental pipeline from corpus size to final valid instances. | "Flow of corpus reduction and proxy-user eligibility filtering leading to the final frozen 258-instance evaluation dataset." |
| 2 | `results/figures/figure_1_model_comparison_all_metrics.png` | Provides the primary aggregate comparison across the four models. | "Aggregate comparison of popularity, TF-IDF, dense semantic, and hybrid citation-aware recommendation across all reported metrics." |
| 3 | `results/figures/extra/figure_11_metric_cdf_ndcg10.png` | Shows robustness of model ordering across the full instance set rather than only by mean values. | "Empirical cumulative distribution of per-instance nDCG@10 across the four recommendation models." |
| 4 | `results/figures/extra/figure_14_pairwise_win_tie_loss_ndcg10.png` | Makes the pairwise comparison evidence easier to interpret than prose alone. | "Per-instance win, tie, and loss counts for pairwise model comparisons on nDCG@10." |
| 5 | `results/figures/extra/figure_18_hybrid_vs_dense_scatter_ndcg10.png` | Directly visualises where the hybrid reranker helps over dense retrieval. | "Per-instance nDCG@10 comparison between dense semantic retrieval and the hybrid citation-aware reranker." |
| 6 | `results/figures/extra/figure_20_performance_by_train_profile_bin.png` | Supports robustness discussion against profile sparsity. | "Mean nDCG@10 by model across train-profile size bins for the frozen evaluation set." |
| 7 | `results/figures/extra/figure_23_performance_by_heldout_year.png` | Supports temporal robustness claims without overcrowding the chapter. | "Mean nDCG@10 by model grouped by held-out publication year." |
| 8 | `results/figures/extra/figure_25_hybrid_top10_promotions_histogram.png` | Gives interpretable evidence for why the hybrid reranker matters. | "Distribution of relevant items promoted into the top 10 by hybrid reranking relative to dense retrieval." |

## Main Body Tables

| Recommended Order | Artifact | Why It Belongs In The Main Body | Suggested Caption Intent |
| --- | --- | --- | --- |
| 1 | `results/final/final_model_metrics.md` | This is the primary aggregate results table and should anchor the results chapter. | "Aggregate ranking metrics for the four models on the shared frozen 258-instance temporal evaluation dataset." |
| 2 | `results/final/paired_model_tests.md` | This is the most concise inferential table currently available and supports cautious significance claims. | "Paired Wilcoxon signed-rank tests on per-instance nDCG@10 for the main model comparisons." |

## Appendix Figures

Recommended appendix figures are:

- `results/figures/figure_3_per_instance_ndcg10_distribution.png`
- `results/figures/figure_4_model_win_counts.png`
- `results/figures/figure_5_hybrid_vs_dense_gain_distribution.png`
- `results/figures/figure_6_hybrid_feature_diagnostics.png`
- `results/figures/extra/figure_7_per_instance_mrr_distribution.png`
- `results/figures/extra/figure_8_per_instance_precision10_distribution.png`
- `results/figures/extra/figure_9_per_instance_recall10_distribution.png`
- `results/figures/extra/figure_10_per_instance_ndcg5_distribution.png`
- `results/figures/extra/figure_12_metric_cdf_mrr.png`
- `results/figures/extra/figure_13_metric_cdf_recall10.png`
- `results/figures/extra/figure_15_pairwise_win_tie_loss_mrr.png`
- `results/figures/extra/figure_16_pairwise_delta_heatmap_ndcg10.png`
- `results/figures/extra/figure_17_pairwise_delta_heatmap_mrr.png`
- `results/figures/extra/figure_19_tfidf_vs_dense_scatter_ndcg10.png`
- `results/figures/extra/figure_21_performance_by_valid_relevance_bin.png`
- `results/figures/extra/figure_22_performance_by_candidate_count_bin.png`
- `results/figures/extra/figure_24_performance_by_proxy_history_year_span.png`
- `results/figures/extra/figure_26_hybrid_rank_change_distribution.png`
- `results/figures/extra/figure_27_hybrid_feature_activation_rates.png`
- `results/figures/extra/figure_28_hybrid_feature_gain_scatter.png`
- `results/figures/extra/figure_29_hybrid_promotions_by_feature_type.png`
- `results/figures/extra/figure_31_train_profile_size_distribution.png`
- `results/figures/extra/figure_32_valid_relevance_count_distribution.png`
- `results/figures/extra/figure_33_candidate_count_distribution.png`
- `results/figures/extra/figure_35_significance_test_summary.png`

## Appendix Tables

Recommended appendix tables are:

- `results/final/extra/appendix_table_1_full_model_metrics.csv`
- `results/final/extra/appendix_table_3_per_instance_best_model_counts.csv`
- `results/final/extra/appendix_table_4_pairwise_win_tie_loss_ndcg10.csv`
- `results/final/extra/appendix_table_5_pairwise_win_tie_loss_mrr.csv`
- `results/final/extra/appendix_table_6_subgroup_performance_train_profile_bins.csv`
- `results/final/extra/appendix_table_7_subgroup_performance_relevance_bins.csv`
- `results/final/extra/appendix_table_8_subgroup_performance_candidate_bins.csv`
- `results/final/extra/appendix_table_9_subgroup_performance_heldout_year.csv`
- `results/final/extra/appendix_table_10_hybrid_feature_diagnostics_expanded.csv`
- `results/final/extra/appendix_table_11_significance_tests_full.csv`
- `results/final/extra/appendix_table_12_artifact_inventory.csv`

## Recommended Chapter 4 Insertion Order

1. Recap the protocol with `results/final/evaluation_protocol_summary.md` and `results/figures/extra/figure_30_instance_count_flow.png`.
2. Insert `results/final/final_model_metrics.md` immediately before the overall comparison narrative.
3. Follow with `results/figures/figure_1_model_comparison_all_metrics.png`.
4. Present the popularity result first, then TF-IDF, then dense semantic, then hybrid reranking.
5. Insert `results/final/paired_model_tests.md` after the dense and hybrid sections, once the descriptive comparison is already established.
6. Use `results/figures/extra/figure_11_metric_cdf_ndcg10.png` and `results/figures/extra/figure_14_pairwise_win_tie_loss_ndcg10.png` when transitioning from aggregate results to robustness and per-instance interpretation.
7. Use `results/figures/extra/figure_18_hybrid_vs_dense_scatter_ndcg10.png` and `results/figures/extra/figure_25_hybrid_top10_promotions_histogram.png` in the hybrid discussion.
8. Use `results/figures/extra/figure_20_performance_by_train_profile_bin.png` and `results/figures/extra/figure_23_performance_by_heldout_year.png` in the subgroup and robustness subsection.
