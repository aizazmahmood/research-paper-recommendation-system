from recommender_system.config import Settings
from recommender_system.openalex_client import OpenAlexClient, build_filter_string


def test_build_filter_string_handles_scalars_sequences_and_bools() -> None:
    filters = {
        "primary_topic.subfield.id": "https://openalex.org/subfields/1702",
        "publication_year": ">2020",
        "type": ["article", "preprint"],
        "has_references": True,
    }

    assert (
        build_filter_string(filters)
        == "primary_topic.subfield.id:1702,publication_year:>2020,type:article|preprint,has_references:true"
    )


def test_client_build_params_include_optional_credentials() -> None:
    settings = Settings(
        openalex_api_key="secret-token",
        openalex_mailto="researcher@example.com",
    )
    client = OpenAlexClient(settings)

    params = client._build_params(
        filters={"publication_year": 2024},
        per_page=5,
        select=["id", "display_name"],
    )

    assert params["filter"] == "publication_year:2024"
    assert params["per-page"] == 5
    assert params["select"] == "id,display_name"
    assert params["mailto"] == "researcher@example.com"
    assert params["api_key"] == "secret-token"
