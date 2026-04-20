from recommender_system.preprocess import preprocess_record


def test_preprocess_record_sets_expected_flags() -> None:
    record = {
        "work_id": "https://openalex.org/W1",
        "title": "Fallback title",
        "display_name": "Display title",
        "publication_year": "2024",
        "publication_date": "2024-01-01",
        "language": "en",
        "cited_by_count": "12",
        "doi": "https://doi.org/10.1000/test",
        "type": "article",
        "has_abstract": "true",
        "abstract_text": "Example abstract.",
        "authors_count": "2",
        "referenced_works_count": "5",
        "source_name": "Venue",
        "primary_topic_id": "https://openalex.org/T1",
        "primary_topic_name": "Topic",
        "primary_topic_field_name": "Computer Science",
        "primary_topic_subfield_name": "Artificial Intelligence",
        "compact_topic_summary": "Topic",
        "compact_authorship_summary": "Alice | Bob",
    }

    processed = preprocess_record(record)

    assert processed["title_final"] == "Display title"
    assert processed["has_valid_title"] is True
    assert processed["has_valid_abstract"] is True
    assert processed["eligible_for_tfidf"] is True
    assert processed["eligible_for_citation_reranker"] is True
