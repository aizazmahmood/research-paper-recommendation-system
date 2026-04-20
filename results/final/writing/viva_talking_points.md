# Viva Talking Points

## Why this problem matters

- Researchers face a large and growing publication space, so ranking relevant papers efficiently is a practical information-access problem.
- A dissertation-scale artefact is useful if it can show that personalised recommendation improves on simple non-personalised baselines under a defensible evaluation protocol.

## Why OpenAlex was used

- OpenAlex provides open scholarly metadata with work identifiers, title, abstract reconstruction fields, authorships, referenced works, and topic metadata.
- That makes it suitable for a reproducible academic artefact without relying on proprietary reading logs or commercial datasets.

## Why author-history proxy users were used

- The project does not use private interaction logs, so authorship history provides a transparent and ethically simpler proxy for user preference.
- Earlier papers by an author create a plausible profile, and a later paper provides a defensible temporal target for evaluation.

## Why offline temporal evaluation was chosen

- The dissertation scope required reproducible offline Top-N evaluation rather than an online user study.
- Temporal splitting reduces future leakage and gives a clearer test of whether earlier history can predict later scholarly interest.

## Why popularity is a weak baseline

- Popularity ignores the proxy user's history and therefore cannot adapt to individual research interests.
- The frozen results show this clearly: popularity is worst on every aggregate metric.

## Why TF-IDF worked well

- The corpus is focused and the main text fields are title plus abstract, so lexical overlap remains informative.
- TF-IDF gives a strong personalised baseline and improves sharply over popularity.

## Why dense did not fully dominate TF-IDF

- Dense retrieval helps on some deeper-rank measures, but the gains over TF-IDF are small and not significant on per-instance nDCG@10.
- TF-IDF still leads on shallow-rank measures and MRR, so the comparison is genuinely mixed rather than one-sided.

## Why hybrid worked best

- Hybrid starts from dense retrieval and adds temporally safe citation-history signals from the user's training papers.
- It achieved the best aggregate metrics, significantly improved over dense and TF-IDF on nDCG@10, and promoted relevant items into the top 10 that dense alone missed.

## What the main limitations are

- The corpus is a deterministic high-citation snapshot, not a random sample.
- The final evaluation set is 258 instances, so it is useful for comparison but still limited for broad generalisation.
- Many proxy-user histories are short, and relevance comes from held-out references rather than explicit user feedback.

## What future work would follow

- Broaden the corpus while preserving the same temporal protocol.
- Test whether richer user histories change the sparse-versus-dense trade-off.
- Refine the citation-aware layer under the same leakage controls.
- Expose the frozen final system through the lightweight demo UI rather than changing the experiment again.
