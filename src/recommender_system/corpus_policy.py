"""Locked dissertation corpus policy definitions."""

from __future__ import annotations


LOCKED_CORPUS_FILTER_V1 = {
    "primary_topic.field.id": "https://openalex.org/fields/17",
    "primary_topic.subfield.id": "https://openalex.org/subfields/1702",
    "publication_year": ">2020",
    "language": "en",
    "has_abstract": True,
    "has_references": True,
    "is_paratext": False,
    "is_retracted": False,
}

LOCKED_CORPUS_SELECT_FIELDS_V1 = [
    "id",
    "title",
    "display_name",
    "publication_year",
    "publication_date",
    "language",
    "cited_by_count",
    "doi",
    "type",
    "abstract_inverted_index",
    "authorships",
    "referenced_works",
    "referenced_works_count",
    "primary_location",
    "primary_topic",
    "topics",
]

DEFAULT_CORPUS_OUTPUT_PREFIX = "openalex_dissertation_corpus_v1"
DEFAULT_CORPUS_PER_PAGE = 100
DEFAULT_CORPUS_PAGES = 3
DEFAULT_CORPUS_SORT = "cited_by_count:desc"
DEFAULT_EXPERIMENTAL_CORPUS_OUTPUT_PREFIX = "openalex_experimental_corpus_v1"
DEFAULT_EXPERIMENTAL_CORPUS_PER_PAGE = 100
DEFAULT_EXPERIMENTAL_CORPUS_PAGES = 20
DEFAULT_TEMPORAL_EVAL_OUTPUT_PREFIX = "openalex_temporal_eval_v1_frozen"
DEFAULT_POPULARITY_BASELINE_OUTPUT_PREFIX = "openalex_popularity_baseline_v1"
DEFAULT_TFIDF_BASELINE_OUTPUT_PREFIX = "openalex_tfidf_baseline_v1"
DEFAULT_MODEL_COMPARISON_OUTPUT_PREFIX = "model_comparison_v1"
DEFAULT_DENSE_BASELINE_OUTPUT_PREFIX = "openalex_dense_baseline_v1"
DEFAULT_MODEL_COMPARISON_V2_OUTPUT_PREFIX = "model_comparison_v2"
DEFAULT_HYBRID_RERANKER_OUTPUT_PREFIX = "openalex_hybrid_reranker_v1"
DEFAULT_MODEL_COMPARISON_V3_OUTPUT_PREFIX = "model_comparison_v3"
DEFAULT_DENSE_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_DENSE_BATCH_SIZE = 32
DEFAULT_HYBRID_RERANK_DEPTH = 100
DEFAULT_QUALITATIVE_INSPECTION_COUNT = 5
DEFAULT_MANUAL_REVIEW_SAMPLE_SIZE = 100
DEFAULT_MANUAL_REVIEW_SEED = 20260321
NARROWING_RELEVANCE_THRESHOLD = 0.85
NARROWING_OFF_SCOPE_THRESHOLD = 0.15
MIN_TEXT_ELIGIBLE_RECORDS_FOR_MODELLING = 1000
MIN_PROXY_CANDIDATES_3_WORKS_2_YEARS = 50
MIN_PROXY_CANDIDATES_5_WORKS_3_YEARS = 20
DEFAULT_TEMPORAL_MIN_WORKS_PER_AUTHOR = 3
DEFAULT_TEMPORAL_MIN_DISTINCT_YEARS = 2
DEFAULT_TEMPORAL_MIN_VALID_TEST_REFERENCES = 1
DEFAULT_TEMPORAL_MIN_TRAIN_PAPERS = 2


def get_locked_corpus_filter_v1() -> dict[str, object]:
    """Return a copy of the locked dissertation corpus filter."""

    return dict(LOCKED_CORPUS_FILTER_V1)
