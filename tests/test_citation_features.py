from recommender_system.citation_features import (
    build_history_citation_profile,
    compute_candidate_citation_features,
)


def test_compute_candidate_citation_features_uses_training_history_only() -> None:
    raw_work_index = {
        "H1": {"referenced_works": ["C1", "X1"]},
        "H2": {"referenced_works": ["C1", "C2"]},
        "C1": {"referenced_works": ["X1", "H1"]},
    }

    history_profile = build_history_citation_profile(["H1", "H2"], raw_work_index)
    features = compute_candidate_citation_features("C1", raw_work_index, history_profile)

    assert features["candidate_in_history_references"] == 1.0
    assert features["candidate_history_reference_frequency"] == 2.0
    assert features["candidate_references_history_overlap_count"] == 1.0
    assert features["candidate_references_history_overlap_jaccard"] == 0.25
    assert features["candidate_cites_training_work"] == 1.0
