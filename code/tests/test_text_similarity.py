from text_similarity import tfidf_cosine_similarities


def test_similar_message_scores_above_unrelated_message() -> None:
    scores = tfidf_cosine_similarities(
        "The bus leaves fifteen minutes early because the road is blocked",
        [
            "Route B bus is leaving early today due to the road closure",
            "Weekend sale on clothing with a discount code",
        ],
    )
    assert scores[0] > scores[1]
    assert scores[0] > 0.1


def test_blank_query_has_zero_similarity() -> None:
    assert tfidf_cosine_similarities("", ["some historical message"]) == [0.0]
