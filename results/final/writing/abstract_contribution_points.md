# Abstract Contribution Points

- A reproducible scholarly recommendation artefact was built around open OpenAlex metadata rather than private user logs.
- The study operationalised user preference through author-history proxy users and evaluated recommendation quality with a leakage-controlled temporal Top-N protocol.
- The frozen evaluation package contains 258 shared split instances with identical candidate-pool and relevance rules across all four models.
- All personalised models outperformed the non-personalised popularity baseline on every aggregate metric.
- The TF-IDF baseline provided a strong sparse personalised benchmark, substantially improving over popularity.
- Dense semantic retrieval was competitive but did not clearly dominate TF-IDF, indicating that sparse lexical matching remains a strong benchmark in this setting.
- The hybrid citation-aware reranker achieved the best overall performance, with aggregate nDCG@10 of `0.155684` and MRR of `0.235759`.
- Paired Wilcoxon tests on per-instance nDCG@10 supported the improvement of TF-IDF over popularity and the improvement of the hybrid reranker over both dense semantic retrieval and TF-IDF.
- The final system combined semantic retrieval with interpretable, temporally safe citation-aware reranking rather than relying on heavier graph models.
