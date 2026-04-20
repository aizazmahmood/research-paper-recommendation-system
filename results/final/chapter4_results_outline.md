# Chapter 4 Results Outline

## Suggested Presentation Order

1. Recap the frozen corpus and temporal split using `results/final/evaluation_protocol_summary.md`.
2. Present `results/final/final_model_metrics.md` as the primary aggregate result table.
3. Show `results/figures/figure_1_model_comparison_all_metrics.png` for the overall model comparison.
4. Discuss the popularity baseline first as the non-personalised anchor.
5. Introduce the TF-IDF personalised baseline and compare it directly with popularity.
6. Introduce the dense semantic baseline and contrast it with TF-IDF.
7. Present the hybrid citation-aware reranker as the final model and compare it with dense first-stage retrieval.
8. Use `results/figures/figure_3_per_instance_ndcg10_distribution.png`, `results/figures/figure_4_model_win_counts.png`, and `results/figures/figure_5_hybrid_vs_dense_gain_distribution.png` for per-instance evidence.
9. Use `results/figures/figure_6_hybrid_feature_diagnostics.png` and the hybrid qualitative examples for interpretation.

## Key Numeric Findings To Mention

- Popularity: nDCG@10=0.032887, MRR=0.062468.
- TF-IDF: nDCG@10=0.122774, MRR=0.205240.
- Dense semantic: nDCG@10=0.123150, MRR=0.196999.
- Hybrid reranker: nDCG@10=0.155684, MRR=0.235759.
- Hybrid vs dense on nDCG@10: +0.032534; hybrid wins on 65 instances, dense wins on 31.

## Suggested Paragraph Structure

- Dataset and split recap: restate the 258-instance frozen split, the author-history proxy setup, and the shared candidate/relevance rules.
- Popularity result: explain that it provides the weakest but necessary non-personalised reference point.
- TF-IDF result: emphasise the jump over popularity and the usefulness of sparse title+abstract matching.
- Dense result: describe its small aggregate gain over TF-IDF on nDCG@10 together with its weaker MRR.
- Hybrid result: explain that adding citation-aware reranking over dense retrieval produced the best overall performance.
- Overall comparison: conclude with the model ordering and reference the per-instance plots to show that gains are not confined to a single instance.
