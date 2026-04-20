from recommender_system.text_utils import reconstruct_abstract_text


def test_reconstruct_abstract_text_orders_tokens_by_position() -> None:
    abstract_inverted_index = {
        "learning": [1],
        "machine": [0],
        "works": [2],
    }

    assert reconstruct_abstract_text(abstract_inverted_index) == "machine learning works"
