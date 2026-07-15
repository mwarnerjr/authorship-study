from authorship.baseline.model import evaluate_baseline, train_baseline
from authorship.data.dataset import Excerpt


def _excerpts(label, author, pattern, n):
    return [
        Excerpt(tokens=list(pattern), label=label, author=author, book_id=1) for _ in range(n)
    ]


def test_train_baseline_separates_authors_with_distinct_function_word_ratios():
    label_names = ["Author A", "Author B"]
    function_words = ["the", "and"]

    # Author A's excerpts are "the"-heavy, Author B's are "and"-heavy --
    # a linear classifier over these two features should separate them
    # cleanly and dev accuracy should be high.
    train = _excerpts(0, "Author A", ["the", "the", "the", "cat"], 30) + _excerpts(
        1, "Author B", ["and", "and", "and", "dog"], 30
    )
    dev = _excerpts(0, "Author A", ["the", "the", "cat", "cat"], 10) + _excerpts(
        1, "Author B", ["and", "and", "dog", "dog"], 10
    )

    result = train_baseline(train, dev, function_words, label_names)
    assert result["dev_accuracy"] > 0.9
    assert set(result["per_author_dev_accuracy"]) == {"Author A", "Author B"}
    assert all(acc is not None for acc in result["per_author_dev_accuracy"].values())


def test_evaluate_baseline_handles_empty_excerpts():
    label_names = ["Author A", "Author B"]
    train = _excerpts(0, "Author A", ["the", "cat"], 10) + _excerpts(1, "Author B", ["and", "dog"], 10)
    result = train_baseline(train, [], ["the", "and"], label_names)
    assert result["dev_accuracy"] == 0.0

    metrics = evaluate_baseline(result["pipeline"], [], ["the", "and"], label_names)
    assert metrics["accuracy"] == 0.0
    assert metrics["per_author_accuracy"] == {"Author A": None, "Author B": None}


def test_train_baseline_with_heuristic_features_still_separates_authors():
    label_names = ["Author A", "Author B"]
    function_words = ["the", "and"]

    train = _excerpts(0, "Author A", ["the", "the", "the", "cat"], 30) + _excerpts(
        1, "Author B", ["and", "and", "and", "dog"], 30
    )
    dev = _excerpts(0, "Author A", ["the", "the", "cat", "cat"], 10) + _excerpts(
        1, "Author B", ["and", "and", "dog", "dog"], 10
    )

    result = train_baseline(train, dev, function_words, label_names, include_heuristic=True)
    assert result["dev_accuracy"] > 0.9

    # 7 columns per excerpt beyond the 2 function words -- confirms the
    # heuristic vector was actually concatenated, not silently ignored.
    assert result["pipeline"].named_steps["scaler"].n_features_in_ == 2 + 7

    metrics = evaluate_baseline(
        result["pipeline"], dev, function_words, label_names, include_heuristic=True
    )
    assert metrics["accuracy"] > 0.9
