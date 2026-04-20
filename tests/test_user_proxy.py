from recommender_system.user_proxy import build_author_statistics


def test_build_author_statistics_counts_candidates() -> None:
    raw_records = [
        {
            "id": "W1",
            "publication_year": 2021,
            "authorships": [{"author": {"id": "A1", "display_name": "Alice"}}],
        },
        {
            "id": "W2",
            "publication_year": 2022,
            "authorships": [{"author": {"id": "A1", "display_name": "Alice"}}],
        },
        {
            "id": "W3",
            "publication_year": 2023,
            "authorships": [{"author": {"id": "A1", "display_name": "Alice"}}],
        },
    ]
    preprocessed = [
        {"work_id": "W1", "eligible_for_dense": "true"},
        {"work_id": "W2", "eligible_for_dense": "true"},
        {"work_id": "W3", "eligible_for_dense": "true"},
    ]

    author_rows, summary = build_author_statistics(raw_records, preprocessed)

    assert len(author_rows) == 1
    assert summary["proxy_candidates_eligible_text_3_works_2_years"] == 1
