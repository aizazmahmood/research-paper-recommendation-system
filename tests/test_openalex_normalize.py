from recommender_system.openalex_normalize import normalize_work


def test_normalize_work_builds_stable_preview_fields() -> None:
    work = {
        "id": "https://openalex.org/W1",
        "title": "Fallback Title",
        "display_name": "Display Title",
        "publication_year": 2024,
        "publication_date": "2024-01-01",
        "language": "en",
        "cited_by_count": 10,
        "doi": "https://doi.org/10.1000/test",
        "type": "article",
        "abstract_inverted_index": {"learning": [1], "machine": [0]},
        "authorships": [
            {"author": {"display_name": "Alice"}},
            {"author": {"display_name": "Bob"}},
        ],
        "referenced_works": ["https://openalex.org/W2"],
        "primary_location": {"source": {"display_name": "Test Venue"}},
        "primary_topic": {
            "id": "https://openalex.org/T1",
            "display_name": "Machine Learning and Algorithms",
            "field": {"display_name": "Computer Science"},
            "subfield": {"display_name": "Artificial Intelligence"},
        },
        "topics": [
            {"display_name": "Machine Learning and Algorithms"},
            {"display_name": "Data Mining and Machine Learning Applications"},
        ],
    }

    record = normalize_work(work)

    assert record["work_id"] == "https://openalex.org/W1"
    assert record["title_final"] == "Display Title"
    assert record["has_abstract"] is True
    assert record["abstract_text"] == "machine learning"
    assert record["authors_count"] == 2
    assert record["source_name"] == "Test Venue"
    assert record["primary_topic_name"] == "Machine Learning and Algorithms"
