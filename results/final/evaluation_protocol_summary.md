# Evaluation Protocol Summary

- Corpus scope: OpenAlex works filtered by `primary_topic.field.id:17,primary_topic.subfield.id:1702,publication_year:>2020,language:en,has_abstract:true,has_references:true,is_paratext:false,is_retracted:false` with 2000 unique works in the experimental corpus snapshot.
- User proxy definition: each OpenAlex author id is treated as a proxy user.
- Temporal split rule: earlier authored papers form the user profile, and one strictly later paper is held out as the test item.
- Relevance construction: held-out paper references are filtered to in-corpus works published no later than the held-out timestamp, with minimum valid test references set to 1.
- Candidate-pool rule: candidates are corpus works available on or before the held-out timestamp, excluding the held-out work itself and the user's training-history items.
- Model 1: non-personalised popularity baseline ranked by global `cited_by_count` within the frozen candidate pool.
- Model 2: TF-IDF content baseline using `combined_text`, a mean centroid over training papers, and temporally valid fitting per cutoff.
- Model 3: dense semantic baseline using the frozen pretrained encoder `sentence-transformers/all-MiniLM-L6-v2` with mean-centroid scoring over precomputed document embeddings.
- Model 4: hybrid citation-aware reranker that starts from dense retrieval and reranks the top 100 candidates with fixed citation-aware features from training-paper reference histories.
- Metrics used: Precision@5, Precision@10, Recall@5, Recall@10, nDCG@5, nDCG@10, and MRR.
- Leakage controls: no future candidates, no held-out item in the user profile, future references removed from relevance, same-timestamp ambiguity excluded from the frozen split, and no held-out references used for hybrid scoring.
- Final frozen evaluation size: 258 shared split instances across all four models.
