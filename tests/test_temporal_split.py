from recommender_system.temporal_split import TemporalThresholds, build_temporal_evaluation_dataset


def test_temporal_split_excludes_same_timestamp_ambiguity() -> None:
    raw_records = [
        {
            "id": "W1",
            "publication_year": 2021,
            "publication_date": "2021-01-01",
            "referenced_works": [],
            "authorships": [{"author": {"id": "A1", "display_name": "Alice"}}],
        },
        {
            "id": "W2",
            "publication_year": 2022,
            "publication_date": "2022-06-01",
            "referenced_works": ["W1"],
            "authorships": [{"author": {"id": "A1", "display_name": "Alice"}}],
        },
        {
            "id": "W3",
            "publication_year": 2022,
            "publication_date": "2022-06-01",
            "referenced_works": ["W1"],
            "authorships": [{"author": {"id": "A1", "display_name": "Alice"}}],
        },
    ]
    preprocessed_records = [
        {
            "work_id": "W1",
            "publication_year": "2021",
            "publication_date": "2021-01-01",
            "eligible_for_dense": "true",
            "cited_by_count": "10",
        },
        {
            "work_id": "W2",
            "publication_year": "2022",
            "publication_date": "2022-06-01",
            "eligible_for_dense": "true",
            "cited_by_count": "9",
        },
        {
            "work_id": "W3",
            "publication_year": "2022",
            "publication_date": "2022-06-01",
            "eligible_for_dense": "true",
            "cited_by_count": "8",
        },
    ]

    proxy_rows, instances, count_rows, summary = build_temporal_evaluation_dataset(
        raw_records,
        preprocessed_records,
        thresholds=TemporalThresholds(),
    )

    assert len(instances) == 0
    assert proxy_rows[0]["exclusion_reason"] == "same_timestamp_ambiguity"
    same_timestamp_row = next(row for row in count_rows if row["name"] == "same_timestamp_ambiguity")
    assert same_timestamp_row["count"] == 1
    assert summary["surviving_instances_have_no_temporal_leakage"] is True


def test_temporal_split_filters_future_and_seen_references() -> None:
    raw_records = [
        {
            "id": "W1",
            "publication_year": 2021,
            "publication_date": "2021-01-01",
            "referenced_works": [],
            "authorships": [{"author": {"id": "A1", "display_name": "Alice"}}],
        },
        {
            "id": "W2",
            "publication_year": 2022,
            "publication_date": "2022-01-01",
            "referenced_works": ["W1"],
            "authorships": [{"author": {"id": "A1", "display_name": "Alice"}}],
        },
        {
            "id": "W3",
            "publication_year": 2023,
            "publication_date": "2023-01-01",
            "referenced_works": ["W1", "W2", "W4", "W6"],
            "authorships": [{"author": {"id": "A1", "display_name": "Alice"}}],
        },
        {
            "id": "W4",
            "publication_year": 2024,
            "publication_date": "2024-01-01",
            "referenced_works": [],
            "authorships": [{"author": {"id": "A2", "display_name": "Bob"}}],
        },
        {
            "id": "W5",
            "publication_year": 2022,
            "publication_date": "2022-06-01",
            "referenced_works": [],
            "authorships": [{"author": {"id": "A2", "display_name": "Bob"}}],
        },
        {
            "id": "W6",
            "publication_year": 2022,
            "publication_date": "2022-07-01",
            "referenced_works": [],
            "authorships": [{"author": {"id": "A3", "display_name": "Cara"}}],
        },
    ]
    preprocessed_records = [
        {
            "work_id": work_id,
            "publication_year": year,
            "publication_date": publication_date,
            "eligible_for_dense": "true",
            "cited_by_count": cited_by_count,
        }
        for work_id, year, publication_date, cited_by_count in [
            ("W1", "2021", "2021-01-01", "10"),
            ("W2", "2022", "2022-01-01", "9"),
            ("W3", "2023", "2023-01-01", "8"),
            ("W4", "2024", "2024-01-01", "7"),
            ("W5", "2022", "2022-06-01", "6"),
            ("W6", "2022", "2022-07-01", "5"),
        ]
    ]

    _, instances, count_rows, summary = build_temporal_evaluation_dataset(
        raw_records,
        preprocessed_records,
        thresholds=TemporalThresholds(
            minimum_works_per_author=3,
            minimum_distinct_years=2,
            minimum_valid_test_references=1,
            minimum_training_papers=2,
            unseen_only=True,
        ),
    )

    assert len(instances) == 1
    instance = instances[0]
    assert instance["heldout_work_id"] == "W3"
    assert instance["train_work_count"] == 2
    assert instance["valid_relevant_count"] == 1
    assert next(row for row in count_rows if row["name"] == "future_reference_filtered")["count"] == 1
    assert summary["total_valid_split_instances"] == 1
