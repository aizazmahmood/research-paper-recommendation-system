# Final Findings Summary

- Ranked by aggregate nDCG@10: Hybrid Citation-Aware (0.155684) > Dense Semantic (0.123150) > TF-IDF (0.122774) > Popularity (0.032887)
- Ranked by aggregate MRR: Hybrid Citation-Aware (0.235759) > TF-IDF (0.205240) > Dense Semantic (0.196999) > Popularity (0.062468)
- The hybrid citation-aware reranker is the overall winner on the frozen split, with the highest aggregate nDCG@10 (`0.155684`) and MRR (`0.235759`).
- All three personalised models outperform the non-personalised popularity baseline on every aggregate metric in the frozen 258-instance evaluation set.
- TF-IDF beats popularity on nDCG@10 in 91 instances, loses in 40, and ties in 127.
- Dense semantic retrieval only partially surpasses TF-IDF: dense is slightly higher on aggregate nDCG@10 (0.123150 vs 0.122774), but TF-IDF is higher on aggregate MRR (0.205240 vs 0.196999). Dense beats TF-IDF on per-instance nDCG@10 in 50 instances, while TF-IDF wins in 59.
- The hybrid reranker adds value over dense retrieval: it improves aggregate nDCG@10 by 0.032534 and MRR by 0.038760, and it beats dense on per-instance nDCG@10 in 65 instances.
- Hybrid reranking changed at least one top-10 position for all 258 evaluated instances and promoted 50 relevant items into the top 10 that were absent from the dense top 10.
