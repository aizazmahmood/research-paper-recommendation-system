from recommender_system.rerankers import HybridRerankerConfig, rerank_dense_candidates


def test_rerank_dense_candidates_promotes_candidate_with_history_citation_signals() -> None:
    scored_candidates = [("C1", 0.9), ("C2", 0.8), ("C3", 0.7)]
    candidate_feature_map = {
        "C1": {
            "candidate_in_history_references": 0.0,
            "candidate_history_reference_frequency": 0.0,
            "candidate_references_history_overlap_count": 0.0,
            "candidate_references_history_overlap_jaccard": 0.0,
            "candidate_cites_training_work": 0.0,
        },
        "C2": {
            "candidate_in_history_references": 1.0,
            "candidate_history_reference_frequency": 2.0,
            "candidate_references_history_overlap_count": 1.0,
            "candidate_references_history_overlap_jaccard": 0.5,
            "candidate_cites_training_work": 1.0,
        },
        "C3": {
            "candidate_in_history_references": 0.0,
            "candidate_history_reference_frequency": 0.0,
            "candidate_references_history_overlap_count": 0.0,
            "candidate_references_history_overlap_jaccard": 0.0,
            "candidate_cites_training_work": 0.0,
        },
    }

    reranked_ids, rerank_rows, summary = rerank_dense_candidates(
        scored_candidates,
        candidate_feature_map,
        config=HybridRerankerConfig(rerank_depth=3),
    )

    assert reranked_ids[0] == "C2"
    assert summary["top_10_changed_count"] == 2
    promoted_row = next(row for row in rerank_rows if row["work_id"] == "C2")
    assert promoted_row["hybrid_rank_after"] == 1
    assert promoted_row["dense_rank_change"] == 1
