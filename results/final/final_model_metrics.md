# Final Model Metrics

- Shared frozen instance count confirmed across all models: 258
- Hybrid rerank depth: 100

| model_key | model_name | valid_instance_count | rerank_depth | precision_at_5 | precision_at_10 | recall_at_5 | recall_at_10 | ndcg_at_5 | ndcg_at_10 | mrr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| popularity | Popularity | 258 | nan | 0.020155 | 0.022868 | 0.025218 | 0.055452 | 0.019877 | 0.032887 | 0.062468 |
| tfidf | TF-IDF | 258 | nan | 0.078295 | 0.062791 | 0.090795 | 0.138208 | 0.111826 | 0.122774 | 0.205240 |
| dense_semantic | Dense Semantic | 258 | nan | 0.075969 | 0.068992 | 0.087762 | 0.144476 | 0.107429 | 0.123150 | 0.196999 |
| hybrid_citation_reranker | Hybrid Citation-Aware | 258 | 100.000000 | 0.101550 | 0.081395 | 0.131710 | 0.184525 | 0.143871 | 0.155684 | 0.235759 |
