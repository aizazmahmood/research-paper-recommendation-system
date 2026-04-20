from recommender_system.metrics import compute_binary_ranking_metrics


def test_compute_binary_ranking_metrics_basic_case() -> None:
    ranked_ids = ["W1", "W2", "W3", "W4", "W5"]
    relevant_ids = {"W2", "W5"}

    metrics = compute_binary_ranking_metrics(ranked_ids, relevant_ids, ks=(5,), include_mrr=True)

    assert metrics["precision_at_5"] == 0.4
    assert metrics["recall_at_5"] == 1.0
    assert metrics["mrr"] == 0.5
