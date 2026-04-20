import json

from recommender_system.text_baselines import evaluate_tfidf_baseline


def test_evaluate_tfidf_baseline_ranks_textually_similar_candidate_first() -> None:
    work_index = {
        "W1": {
            "work_id": "W1",
            "title_final": "Graph neural networks",
            "combined_text": "graph neural networks message passing",
            "publication_year": 2021,
            "publication_date": "2021-01-01",
            "cited_by_count": 10,
        },
        "W2": {
            "work_id": "W2",
            "title_final": "Neural networks for graphs",
            "combined_text": "neural networks for graphs and graph learning",
            "publication_year": 2022,
            "publication_date": "2022-01-01",
            "cited_by_count": 8,
        },
        "W3": {
            "work_id": "W3",
            "title_final": "Database transactions",
            "combined_text": "database systems relational transactions storage",
            "publication_year": 2022,
            "publication_date": "2022-06-01",
            "cited_by_count": 9,
        },
        "W4": {
            "work_id": "W4",
            "title_final": "Graph neural network survey",
            "combined_text": "graph neural network survey",
            "publication_year": 2023,
            "publication_date": "2023-01-01",
            "cited_by_count": 7,
        },
    }
    temporal_instances = [
        {
            "proxy_user_id": "A1",
            "proxy_user_name": "Alice",
            "heldout_work_id": "W4",
            "heldout_publication_date": "2023-01-01",
            "train_work_ids": json.dumps(["W1"]),
            "train_work_count": "1",
            "valid_relevant_work_ids": json.dumps(["W2"]),
            "valid_relevant_count": "1",
            "candidate_work_ids": json.dumps(["W2", "W3"]),
            "candidate_count": "2",
        }
    ]

    metric_rows, summary = evaluate_tfidf_baseline(temporal_instances, work_index)

    assert summary["evaluated_instances"] == 1
    assert json.loads(metric_rows[0]["top_10_recommendation_ids"])[0] == "W2"
    assert metric_rows[0]["mrr"] == 1.0
