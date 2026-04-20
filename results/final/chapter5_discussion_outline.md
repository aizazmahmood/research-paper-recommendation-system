# Chapter 5 Discussion Outline

## Interpreting The Results

- Personalisation clearly matters in this setting because all personalised models outperform popularity on every aggregate metric.
- TF-IDF remains strong at shallow ranks because exact lexical overlap in titles and abstracts is often sufficient to recover close topic neighbours for small author histories.
- Dense retrieval helps only partially over TF-IDF: dense wins over TF-IDF on 50 instances by nDCG@10, but TF-IDF still wins on 59, which matches the close aggregate gap.
- The hybrid reranker likely helps because it preserves dense semantic retrieval but adds lightweight citation-history cues, improving hybrid over dense by 0.032534 on aggregate nDCG@10 and winning on 65 instances.

## Limitations To Acknowledge

- The corpus is a deterministic high-citation snapshot rather than a random sample of all relevant AI papers.
- Many proxy users have short historical profiles, which can cap profile fidelity for both sparse and dense methods.
- Relevance is inferred from held-out references, not from explicit user interaction data.
- The study remains focused on a constrained OpenAlex AI subfield slice.

## Reasonable Future Work

- Expand the corpus while keeping the same temporal evaluation protocol to test whether the ordering remains stable.
- Evaluate whether larger author histories or broader subfield coverage change the sparse-vs-dense trade-off.
- Explore citation-aware feature refinement without changing the frozen evaluation rules.
- Surface the final frozen models and evidence package through the lightweight demo UI, rather than adding new recommenders.
