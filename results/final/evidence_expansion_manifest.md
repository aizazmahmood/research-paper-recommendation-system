# Evidence Expansion Manifest

Shared frozen comparison instance count: **258**

## Figures

| Artifact | Path | What It Shows | Why It Is Useful | Best Placement | Status |
| --- | --- | --- | --- | --- | --- |
| figure_7_per_instance_mrr_distribution.png | results/figures/extra/figure_7_per_instance_mrr_distribution.png | Per-instance MRR spread across the four completed models. | Supports discussion of ranking consistency beyond aggregate MRR means. | Appendix; Viva backup material | Generated |
| figure_8_per_instance_precision10_distribution.png | results/figures/extra/figure_8_per_instance_precision10_distribution.png | Per-instance Precision@10 spread across all models. | Shows how often each model retrieves relevant papers in the top ten. | Appendix | Generated |
| figure_9_per_instance_recall10_distribution.png | results/figures/extra/figure_9_per_instance_recall10_distribution.png | Per-instance Recall@10 spread across all models. | Supports interpretation of deeper retrieval coverage. | Appendix; Discussion chapter | Generated |
| figure_10_per_instance_ndcg5_distribution.png | results/figures/extra/figure_10_per_instance_ndcg5_distribution.png | Per-instance nDCG@5 spread across the four models. | Adds shallow-rank evidence alongside the main nDCG@10 comparison. | Appendix | Generated |
| figure_11_metric_cdf_ndcg10.png | results/figures/extra/figure_11_metric_cdf_ndcg10.png | Empirical cumulative distributions of per-instance nDCG@10 for all models. | Shows robustness of model ordering across the full instance set. | Main Results chapter; Viva backup material | Generated |
| figure_12_metric_cdf_mrr.png | results/figures/extra/figure_12_metric_cdf_mrr.png | Empirical cumulative distributions of per-instance MRR for all models. | Supports comparison of reciprocal-rank behaviour beyond means. | Appendix; Discussion chapter | Generated |
| figure_13_metric_cdf_recall10.png | results/figures/extra/figure_13_metric_cdf_recall10.png | Empirical cumulative distributions of per-instance Recall@10 for all models. | Helps show how often each model achieves stronger relevant-item coverage. | Appendix | Generated |
| figure_14_pairwise_win_tie_loss_ndcg10.png | results/figures/extra/figure_14_pairwise_win_tie_loss_ndcg10.png | Per-instance win, tie, and loss counts for each model pair on nDCG@10. | Supports fair pairwise comparison and robustness discussion. | Main Results chapter; Viva backup material | Generated |
| figure_15_pairwise_win_tie_loss_mrr.png | results/figures/extra/figure_15_pairwise_win_tie_loss_mrr.png | Per-instance win, tie, and loss counts for each model pair on MRR. | Adds a complementary pairwise view using reciprocal-rank evidence. | Appendix | Generated |
| figure_16_pairwise_delta_heatmap_ndcg10.png | results/figures/extra/figure_16_pairwise_delta_heatmap_ndcg10.png | Heatmap of mean per-instance nDCG@10 deltas for all model pairs. | Provides compact evidence of aggregate pairwise separation. | Appendix; Viva backup material | Generated |
| figure_17_pairwise_delta_heatmap_mrr.png | results/figures/extra/figure_17_pairwise_delta_heatmap_mrr.png | Heatmap of mean per-instance MRR deltas for all model pairs. | Complements the nDCG@10 delta view with MRR evidence. | Appendix | Generated |
| figure_18_hybrid_vs_dense_scatter_ndcg10.png | results/figures/extra/figure_18_hybrid_vs_dense_scatter_ndcg10.png | Per-instance dense semantic vs hybrid nDCG@10 scores with an equality line. | Directly shows where the citation-aware reranker helps over dense retrieval. | Main Results chapter; Viva backup material | Generated |
| figure_19_tfidf_vs_dense_scatter_ndcg10.png | results/figures/extra/figure_19_tfidf_vs_dense_scatter_ndcg10.png | Per-instance TF-IDF vs dense semantic nDCG@10 scores with an equality line. | Supports the discussion that dense does not uniformly beat sparse text. | Discussion chapter; Appendix | Generated |
| figure_20_performance_by_train_profile_bin.png | results/figures/extra/figure_20_performance_by_train_profile_bin.png | Mean nDCG@10 by model across train-profile size bins. | Supports robustness analysis against profile sparsity. | Main Results chapter; Discussion chapter | Generated |
| figure_21_performance_by_valid_relevance_bin.png | results/figures/extra/figure_21_performance_by_valid_relevance_bin.png | Mean nDCG@10 by model across valid relevance-count bins. | Shows how relevance-set size changes evaluation behaviour. | Discussion chapter; Appendix | Generated |
| figure_22_performance_by_candidate_count_bin.png | results/figures/extra/figure_22_performance_by_candidate_count_bin.png | Mean nDCG@10 by model across candidate-pool size bins. | Adds evidence on ranking robustness as the search space grows. | Appendix | Generated |
| figure_23_performance_by_heldout_year.png | results/figures/extra/figure_23_performance_by_heldout_year.png | Mean nDCG@10 by model for each held-out publication year. | Supports temporal robustness discussion on the frozen split. | Main Results chapter; Discussion chapter | Generated |
| figure_24_performance_by_proxy_history_year_span.png | results/figures/extra/figure_24_performance_by_proxy_history_year_span.png | Mean nDCG@10 by model across profile year-span bins. | Shows how broader user-history coverage affects model performance. | Appendix; Discussion chapter | Generated |
| figure_25_hybrid_top10_promotions_histogram.png | results/figures/extra/figure_25_hybrid_top10_promotions_histogram.png | Histogram of relevant items promoted into the hybrid top ten vs dense. | Provides interpretable evidence for the reranker's practical value. | Main Results chapter; Viva backup material | Generated |
| figure_26_hybrid_rank_change_distribution.png | results/figures/extra/figure_26_hybrid_rank_change_distribution.png | Distribution of how many top-ten positions changed after hybrid reranking. | Shows that the reranker materially reorders dense retrieval outputs. | Appendix | Generated |
| figure_27_hybrid_feature_activation_rates.png | results/figures/extra/figure_27_hybrid_feature_activation_rates.png | Average activation rates of the citation-aware features used in reranking. | Helps explain which temporally safe citation signals are actually present. | Discussion chapter; Viva backup material | Generated |
| figure_28_hybrid_feature_gain_scatter.png | results/figures/extra/figure_28_hybrid_feature_gain_scatter.png | Per-instance hybrid-over-dense nDCG@10 gain against key citation-feature summaries. | Supports interpretation of when citation-aware reranking helps. | Discussion chapter; Appendix | Generated |
| figure_29_hybrid_promotions_by_feature_type.png | results/figures/extra/figure_29_hybrid_promotions_by_feature_type.png | Counts of promoted hybrid top-ten items with active citation-aware feature signals. | Provides concrete evidence about what kinds of items the reranker promotes. | Discussion chapter; Viva backup material | Generated |
| figure_30_instance_count_flow.png | results/figures/extra/figure_30_instance_count_flow.png | Stage-count summary from corpus size to final valid temporal instances. | Provides a concise experimental context figure for methodology/results recap. | Main Results chapter; Viva backup material | Generated |
| figure_31_train_profile_size_distribution.png | results/figures/extra/figure_31_train_profile_size_distribution.png | Distribution of train-profile sizes across the frozen valid instances. | Grounds interpretation of user-profile sparsity. | Appendix; Discussion chapter | Generated |
| figure_32_valid_relevance_count_distribution.png | results/figures/extra/figure_32_valid_relevance_count_distribution.png | Distribution of valid in-corpus relevance counts across frozen instances. | Helps contextualise metric sensitivity to relevance-set size. | Appendix | Generated |
| figure_33_candidate_count_distribution.png | results/figures/extra/figure_33_candidate_count_distribution.png | Distribution of candidate-pool sizes across frozen instances. | Documents the ranking search-space size used for fair model comparison. | Appendix | Generated |
| figure_34_model_runtime_context.png | results/figures/extra/figure_34_model_runtime_context.png | Relative runtime context across the four models. | Would support practical-efficiency discussion if runtime metadata existed. | Appendix | Skipped: No saved runtime metadata exists in the completed model artifacts. |
| figure_35_significance_test_summary.png | results/figures/extra/figure_35_significance_test_summary.png | Visual summary of saved paired significance tests on per-instance nDCG@10. | Supports claims about which pairwise differences are statistically credible. | Main Results chapter; Viva backup material | Generated |

## Appendix Tables

| Artifact | Path | What It Shows | Why It Is Useful | Best Placement | Status |
| --- | --- | --- | --- | --- | --- |
| appendix_table_1_full_model_metrics.csv | results/final/extra/appendix_table_1_full_model_metrics.csv | Aggregate metrics for all four models with the shared frozen instance count. | Provides a clean appendix copy of the final headline numbers. | Appendix | Generated |
| appendix_table_2_full_model_metrics.md | results/final/extra/appendix_table_2_full_model_metrics.md | Markdown rendering of the full aggregate model metrics table. | Convenient for dissertation drafting and appendix inclusion. | Appendix | Generated |
| appendix_table_3_per_instance_best_model_counts.csv | results/final/extra/appendix_table_3_per_instance_best_model_counts.csv | Counts of best-performing models per instance for nDCG@10, MRR, and Recall@10. | Adds per-instance interpretation alongside aggregate means. | Appendix; Discussion chapter | Generated |
| appendix_table_4_pairwise_win_tie_loss_ndcg10.csv | results/final/extra/appendix_table_4_pairwise_win_tie_loss_ndcg10.csv | Pairwise win, tie, and loss counts for nDCG@10. | Provides concrete pairwise evidence behind the model ordering. | Appendix | Generated |
| appendix_table_5_pairwise_win_tie_loss_mrr.csv | results/final/extra/appendix_table_5_pairwise_win_tie_loss_mrr.csv | Pairwise win, tie, and loss counts for MRR. | Provides complementary pairwise evidence using reciprocal rank. | Appendix | Generated |
| appendix_table_6_subgroup_performance_train_profile_bins.csv | results/final/extra/appendix_table_6_subgroup_performance_train_profile_bins.csv | Model metrics grouped by train-profile size bins. | Supports sparsity and fairness discussion. | Appendix; Discussion chapter | Generated |
| appendix_table_7_subgroup_performance_relevance_bins.csv | results/final/extra/appendix_table_7_subgroup_performance_relevance_bins.csv | Model metrics grouped by valid relevance-count bins. | Supports interpretation of metric behaviour across relevance densities. | Appendix | Generated |
| appendix_table_8_subgroup_performance_candidate_bins.csv | results/final/extra/appendix_table_8_subgroup_performance_candidate_bins.csv | Model metrics grouped by candidate-count bins. | Documents robustness as the recommendation search space changes. | Appendix | Generated |
| appendix_table_9_subgroup_performance_heldout_year.csv | results/final/extra/appendix_table_9_subgroup_performance_heldout_year.csv | Model metrics grouped by held-out publication year. | Adds temporal robustness evidence for the frozen split. | Appendix; Discussion chapter | Generated |
| appendix_table_10_hybrid_feature_diagnostics_expanded.csv | results/final/extra/appendix_table_10_hybrid_feature_diagnostics_expanded.csv | Expanded citation-feature summaries, activation rates, and promotion diagnostics. | Provides interpretable evidence for why the reranker changed rankings. | Appendix; Viva backup material | Generated |
| appendix_table_11_significance_tests_full.csv | results/final/extra/appendix_table_11_significance_tests_full.csv | Saved paired significance tests for per-instance nDCG@10. | Supports evidence-driven claims about pairwise differences. | Appendix; Viva backup material | Generated |
| appendix_table_12_artifact_inventory.csv | results/final/extra/appendix_table_12_artifact_inventory.csv | Inventory of important final dissertation artifacts, paths, and purposes. | Helps chapter writing, appendix referencing, and viva preparation. | Appendix; Viva backup material | Generated |

## Recommended Figure Subset

### Best 6 For The Main Dissertation Body
- `figure_11_metric_cdf_ndcg10.png`
- `figure_14_pairwise_win_tie_loss_ndcg10.png`
- `figure_18_hybrid_vs_dense_scatter_ndcg10.png`
- `figure_20_performance_by_train_profile_bin.png`
- `figure_23_performance_by_heldout_year.png`
- `figure_25_hybrid_top10_promotions_histogram.png`

### Best 6 For Appendices
- `figure_7_per_instance_mrr_distribution.png`
- `figure_12_metric_cdf_mrr.png`
- `figure_16_pairwise_delta_heatmap_ndcg10.png`
- `figure_21_performance_by_valid_relevance_bin.png`
- `figure_24_performance_by_proxy_history_year_span.png`
- `figure_33_candidate_count_distribution.png`

### Best 4 For Viva Slides
- `figure_18_hybrid_vs_dense_scatter_ndcg10.png`
- `figure_25_hybrid_top10_promotions_histogram.png`
- `figure_29_hybrid_promotions_by_feature_type.png`
- `figure_35_significance_test_summary.png`