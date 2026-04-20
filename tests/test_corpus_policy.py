from recommender_system.corpus_policy import get_locked_corpus_filter_v1
from recommender_system.openalex_client import build_filter_string


def test_locked_corpus_filter_matches_expected_policy() -> None:
    filters = get_locked_corpus_filter_v1()

    assert filters["primary_topic.field.id"] == "https://openalex.org/fields/17"
    assert filters["primary_topic.subfield.id"] == "https://openalex.org/subfields/1702"
    assert filters["publication_year"] == ">2020"
    assert filters["language"] == "en"


def test_locked_corpus_filter_builds_expected_string() -> None:
    filter_string = build_filter_string(get_locked_corpus_filter_v1())

    assert filter_string == (
        "primary_topic.field.id:17,"
        "primary_topic.subfield.id:1702,"
        "publication_year:>2020,"
        "language:en,"
        "has_abstract:true,"
        "has_references:true,"
        "is_paratext:false,"
        "is_retracted:false"
    )
