from authorship.baseline.delta import (
    build_author_profiles,
    classify_by_delta,
    delta_zscore_stats,
    evaluate_delta,
)
from authorship.data.dataset import Excerpt


def _vectorize(excerpt):
    # Trivial 2-feature vectorizer: [count of "x", count of "y"] per excerpt.
    return [excerpt.tokens.count("x"), excerpt.tokens.count("y")]


def test_build_author_profiles_averages_per_author():
    excerpts = [
        Excerpt(tokens=["x", "x"], label=0, author="A", book_id=1),  # [2, 0]
        Excerpt(tokens=["x"], label=0, author="A", book_id=1),  # [1, 0]
        Excerpt(tokens=["y", "y"], label=1, author="B", book_id=1),  # [0, 2]
    ]
    profiles = build_author_profiles(excerpts, _vectorize)
    assert profiles["A"] == [1.5, 0.0]
    assert profiles["B"] == [0.0, 2.0]


def test_delta_zscore_stats_computed_across_profiles_not_excerpts():
    # Two authors, feature 0 values [1.0, 3.0] -> mean=2.0, variance=1.0, std=1.0
    # feature 1 constant [5.0, 5.0] -> std=0.0
    profiles = {"A": [1.0, 5.0], "B": [3.0, 5.0]}
    means, stds = delta_zscore_stats(profiles)
    assert means == [2.0, 5.0]
    assert stds == [1.0, 0.0]


def test_classify_by_delta_picks_nearest_profile():
    profiles = {"A": [0.0, 0.0], "B": [10.0, 10.0]}
    means, stds = [5.0, 5.0], [5.0, 5.0]
    label_names = ["A", "B"]

    # Vector near A's profile in raw space -> nearest z-scored distance to A.
    predicted = classify_by_delta([1.0, 1.0], profiles, means, stds, label_names)
    assert label_names[predicted] == "A"

    predicted = classify_by_delta([9.0, 9.0], profiles, means, stds, label_names)
    assert label_names[predicted] == "B"


def test_evaluate_delta_separates_clearly_distinct_authors():
    label_names = ["Author A", "Author B"]
    train = [
        Excerpt(tokens=["x"] * 5, label=0, author="Author A", book_id=1) for _ in range(10)
    ] + [Excerpt(tokens=["y"] * 5, label=1, author="Author B", book_id=1) for _ in range(10)]
    dev = [
        Excerpt(tokens=["x"] * 5, label=0, author="Author A", book_id=2) for _ in range(5)
    ] + [Excerpt(tokens=["y"] * 5, label=1, author="Author B", book_id=2) for _ in range(5)]

    result = evaluate_delta(train, dev, _vectorize, label_names)
    assert result["accuracy"] == 1.0
    assert result["per_author_accuracy"] == {"Author A": 1.0, "Author B": 1.0}


def test_evaluate_delta_handles_empty_eval_excerpts():
    label_names = ["Author A", "Author B"]
    train = [
        Excerpt(tokens=["x"], label=0, author="Author A", book_id=1),
        Excerpt(tokens=["y"], label=1, author="Author B", book_id=1),
    ]
    result = evaluate_delta(train, [], _vectorize, label_names)
    assert result["accuracy"] == 0.0
    assert result["per_author_accuracy"] == {"Author A": None, "Author B": None}
