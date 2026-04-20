from recommender_system.corpus_audit import audit_corpus


def test_audit_corpus_summarizes_basic_fields() -> None:
    normalized_records = [
        {
            "title": "A",
            "display_name": "A",
            "title_final": "A",
            "abstract_text": "abstract",
            "publication_year": "2024",
            "type": "article",
            "source_name": "Venue 1",
            "primary_topic_name": "Topic 1",
            "authors_count": "2",
            "referenced_works_count": "5",
        },
        {
            "title": "",
            "display_name": "B",
            "title_final": "B",
            "abstract_text": "",
            "publication_year": "2023",
            "type": "preprint",
            "source_name": "Venue 2",
            "primary_topic_name": "Topic 2",
            "authors_count": "1",
            "referenced_works_count": "0",
        },
    ]
    raw_records = [
        {"referenced_works": ["W1"]},
        {"referenced_works": None},
    ]

    summary = audit_corpus(normalized_records, raw_records)

    assert summary["total_records"] == 2
    assert summary["missingness"]["title"]["missing_count"] == 1
    assert summary["missingness"]["abstract_text"]["missing_count"] == 1
    assert summary["missingness"]["referenced_works"]["missing_count"] == 1
    assert summary["type_distribution"][0]["type"] == "article"
