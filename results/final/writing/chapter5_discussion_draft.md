# Chapter 5 Discussion Draft Support

This document is a writing-support artifact grounded in the frozen experiment outputs already saved in the repository. It is intended to accelerate dissertation drafting for Chapter 5, not to replace final scholarly revision.

## 5.1 Interpretation of the main findings

The completed experiment supports a clear overall interpretation. Personalisation matters in this problem setting. All three personalised models outperform the non-personalised popularity baseline on every aggregate metric in `results/final/final_model_metrics.csv`. Within the personalised family, the results are not simply linear. TF-IDF provides a strong sparse baseline, dense semantic retrieval is competitive but only partially stronger, and the hybrid citation-aware reranker is the best overall model on the frozen split.

This hierarchy is strongest when stated in evidence-based rather than absolute terms. By nDCG@10, the ordering is Hybrid Citation-Aware (`0.155684`) > Dense Semantic (`0.123150`) > TF-IDF (`0.122774`) > Popularity (`0.032887`). By MRR, the ordering is Hybrid Citation-Aware (`0.235759`) > TF-IDF (`0.205240`) > Dense Semantic (`0.196999`) > Popularity (`0.062468`). The most defensible interpretation is therefore that hybrid reranking gives the best overall balance, while the sparse-versus-dense comparison remains close and metric-dependent.

## 5.2 Why popularity performs poorly

The popularity baseline is useful as a methodological anchor, but its poor performance is unsurprising under the frozen evaluation protocol. Popularity is not conditioned on author history, does not use title or abstract text, and does not account for citation links from the proxy user's prior work. It therefore ignores almost all of the user-specific information that the other three models exploit. This is consistent with the large aggregate gap between popularity and the personalised approaches in `results/final/final_model_metrics.csv`.

The same conclusion is supported by the paired and per-instance evidence. TF-IDF significantly exceeds popularity on per-instance nDCG@10 (Wilcoxon p=`9.469593375947296e-09` in `results/final/paired_model_tests.csv`), and `results/final/per_instance_gain_summary.md` shows that TF-IDF beats popularity on 91 instances while losing on only 40. In practical terms, a non-personalised citation-count ranking is simply too coarse for a temporally constrained scholarly recommendation task where the evaluation target is derived from a specific author's later paper.

## 5.3 Why TF-IDF performs strongly

TF-IDF performs strongly because the experiment is based on title and abstract text within a focused AI subfield slice, and those fields retain a large amount of discriminative lexical information. This explanation should be expressed cautiously, but it is consistent with the observed behaviour: TF-IDF substantially improves on popularity and remains very competitive even against dense semantic retrieval. In particular, TF-IDF exceeds dense semantic retrieval on Precision@5, nDCG@5, and MRR, which indicates that exact or near-exact lexical matching remains valuable at shallow ranks.

The train-profile statistics also help explain why a sparse baseline can remain strong. `results/final/final_limitations_summary.md` reports short author histories overall, with mean train profile size `2.84` and median `2.0`. In such a setting, a precise lexical centroid derived from a small number of authored papers may retain highly concentrated topical cues, especially when the corpus itself is already filtered to Computer Science / Artificial Intelligence content. The result is not that TF-IDF is universally superior, but rather that it is a strong and necessary personalised baseline in this specific evaluation design.

## 5.4 Why dense semantic retrieval helps but does not dominate TF-IDF

Dense semantic retrieval helps, but the evidence does not support a claim of clear dominance over TF-IDF. Its aggregate nDCG@10 (`0.123150`) and Recall@10 (`0.144476`) are slightly higher than TF-IDF's (`0.122774` and `0.138208` respectively), and its Precision@10 is also higher (`0.068992` versus `0.062791`). This pattern is consistent with the idea that dense representations can recover semantically related items beyond strict lexical overlap, particularly beyond the very top of the ranked list.

At the same time, dense semantic retrieval underperforms TF-IDF on Precision@5, nDCG@5, and MRR, and the paired nDCG@10 comparison is not statistically significant (p=`0.7394619265525532`). `results/final/per_instance_gain_summary.md` further shows a split picture: dense wins over TF-IDF on 50 instances, TF-IDF wins on 59, and 149 instances are tied. The most academically defensible interpretation is therefore that dense semantic retrieval is competitive and helpful for some instances, especially at deeper ranks, but it does not displace the sparse baseline as the clearly superior personalised model.

## 5.5 Why the hybrid citation-aware reranker improves overall performance

The hybrid reranker is the clearest positive result in the completed experiment. It starts from the dense first-stage ranking and then adds lightweight citation-aware signals that are temporally safe because they are derived only from the proxy user's training papers and candidate-side information available before the held-out cutoff. This design allows the reranker to preserve the semantic generalisation of dense retrieval while injecting additional structure from scholarly reference behaviour.

The saved diagnostics support this interpretation. `results/tables/openalex_hybrid_reranker_v1_feature_diagnostics.csv` reports that the reranker changed at least one top-10 position for all 258 instances and promoted 50 relevant items into the top 10 that were not present in the dense top 10. The expanded diagnostics in `results/final/extra/appendix_table_10_hybrid_feature_diagnostics_expanded.csv` show that promoted items almost always had non-zero history-overlap signals: 444 of 446 promoted items had non-zero overlap count and non-zero overlap Jaccard, while 316 promoted items were directly present in the user's history reference set. These results do not prove causal importance for each feature independently, but they do support the claim that citation-aware information contributed meaningfully to the improved ranking outcomes.

## 5.6 Relation of the findings to the project aims and research questions

At the level of project aims, the experiment supports the central practical objective of designing and evaluating a personalised research publication recommender that is both reproducible and academically defensible. The frozen package demonstrates that a non-personalised popularity baseline is inadequate, that simple personalised text models already provide strong gains, and that a lightweight citation-aware reranker can improve further without abandoning interpretability or leakage control.

Because the repository does not contain a separately numbered dissertation research-question file, the safest way to write this section is to relate the findings to the fixed practical objectives already encoded in the project scope. On that basis, the experiment answers four core questions in a useful way: whether personalisation helps, whether sparse text remains a strong baseline, whether dense semantics clearly supersede sparse methods, and whether citation-aware reranking adds value over dense retrieval. The frozen results support affirmative answers to the first and fourth questions, a strongly affirmative answer for TF-IDF versus popularity, and only a qualified answer for dense versus TF-IDF.

## 5.7 Practical implications for personalised scholarly recommendation

Several practical implications follow from the frozen results. First, a strong scholarly recommender in this problem setting does not require the most complex model as its starting point. TF-IDF already provides substantial value and should be treated as a serious benchmark rather than a trivial baseline. Second, dense semantic retrieval is useful, but deploying it without comparison to a sparse baseline would be methodologically weak because the observed advantage is limited and not statistically supported on per-instance nDCG@10.

Third, the hybrid reranker provides a pragmatic architecture for scholarly recommendation. It does not require a heavy citation-graph model, yet it still benefits from citation-aware information. This makes it easier to justify academically and easier to maintain practically. For a lightweight scholarly recommender artefact, this combination of dense retrieval plus interpretable citation-aware reranking is likely to be more defensible than either a popularity-only approach or an opaque, over-engineered graph method.

## 5.8 Limitations of the study

The limitations section should remain tightly aligned with the saved evidence package. The first limitation is dataset construction. `results/final/final_limitations_summary.md` notes that the corpus snapshot was built with deterministic `cited_by_count:desc` ordering, so inclusion is not independent of citation prominence. The second limitation is scale. The final evaluation set contains 258 valid proxy-user instances, which is enough for model comparison but still modest for broad generalisation claims.

The third limitation concerns profile depth. Proxy-user histories are short for many authors, with train profile size ranging from 2 to 17 and a mean of `2.84`. The fourth limitation concerns relevance definition: relevance is inferred from filtered held-out references rather than from explicit user feedback. The fifth limitation is scope: the corpus is intentionally focused on an English-language AI subfield slice rather than the whole of scholarly communication. Finally, environment-specific execution constraints affected which interpreter was used for some packaging steps, although this does not change the frozen model results themselves. No limitation beyond these evidenced points should be added without new support.

## 5.9 Future work

Future work should follow from the observed strengths and weaknesses of the frozen study. A first direction is broader evaluation rather than immediate model proliferation. Expanding the corpus while preserving the same temporal protocol would test whether the current ordering remains stable under wider topical and temporal coverage. A second direction is richer user modelling. Longer or more diverse author histories may clarify whether dense semantic retrieval becomes more clearly advantageous when profile sparsity is reduced.

A third direction is controlled refinement of the citation-aware layer. The hybrid results suggest that citation-history signals add real value, but the present reranker uses a fixed, interpretable weighting scheme rather than any tuned or learned combination. Further work could examine whether development-set calibration improves robustness while preserving the leakage controls already established here. A final direction is practical demonstration rather than further experimentation: the frozen models and evidence package are now suitable for a lightweight demo UI that showcases the final system without changing the evaluation design.

## 5.10 Concluding discussion

The strongest overall conclusion is that personalised scholarly recommendation is feasible and meaningfully beneficial within the locked dissertation scope. Popularity alone is inadequate. TF-IDF remains a strong personalised baseline and should not be dismissed. Dense semantic retrieval contributes useful semantic matching but does not fully dominate the sparse baseline in this experiment. The hybrid citation-aware reranker is the best overall model because it combines semantic retrieval with temporally safe citation-history cues in a way that improves both aggregate and paired-comparison evidence.

For the final dissertation chapter, the discussion should therefore emphasise balance rather than overstatement. The study does not prove that dense methods are always superior, nor does it show that citation-aware reranking solves every instance. What it does show, credibly and reproducibly, is that the chosen hybrid design offers the strongest overall performance on the frozen evaluation package and that this conclusion is supported by both descriptive metrics and paired statistical evidence.
