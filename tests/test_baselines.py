from recommender_system.baselines import rank_candidate_ids_by_popularity


def test_rank_candidate_ids_by_popularity_descending() -> None:
    work_index = {
        "W1": {"cited_by_count": 10},
        "W2": {"cited_by_count": 25},
        "W3": {"cited_by_count": 25},
    }

    ranked_ids = rank_candidate_ids_by_popularity(["W1", "W3", "W2"], work_index)

    assert ranked_ids == ["W2", "W3", "W1"]
