# Paired Model Tests

- Test method: Wilcoxon signed-rank on per-instance nDCG@10.

| metric_name | model_a | model_b | paired_instances | nonzero_pairs | mean_delta_a_minus_b | median_delta_a_minus_b | wilcoxon_statistic | p_value | performed | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ndcg_at_10 | tfidf | popularity | 258 | 131 | 0.089887 | 0.000000 | 1824.500000 | 0.000000 | True | Wilcoxon signed-rank test on per-instance nDCG@10. |
| ndcg_at_10 | dense_semantic | tfidf | 258 | 109 | 0.000375 | 0.000000 | 2887.500000 | 0.739462 | True | Wilcoxon signed-rank test on per-instance nDCG@10. |
| ndcg_at_10 | hybrid_citation_reranker | dense_semantic | 258 | 96 | 0.032534 | 0.000000 | 975.000000 | 0.000001 | True | Wilcoxon signed-rank test on per-instance nDCG@10. |
| ndcg_at_10 | hybrid_citation_reranker | tfidf | 258 | 122 | 0.032909 | 0.000000 | 2655.500000 | 0.005105 | True | Wilcoxon signed-rank test on per-instance nDCG@10. |
