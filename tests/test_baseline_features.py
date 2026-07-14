from authorship.baseline.features import (
    build_feature_matrix,
    char_ngrams,
    excerpt_char_ngram_vector,
    excerpt_feature_vector,
    select_char_ngrams,
    select_function_words,
)
from authorship.data.dataset import Excerpt


def test_select_function_words_picks_most_frequent_first():
    counts = {"the": 100, "and": 80, "rare": 2, "of": 90}
    assert select_function_words(counts, top_n=3) == ["the", "of", "and"]


def test_select_function_words_respects_top_n():
    counts = {f"tok{i}": i for i in range(10)}
    assert len(select_function_words(counts, top_n=4)) == 4


def test_excerpt_feature_vector_is_relative_frequency():
    excerpt = Excerpt(tokens=["the", "cat", "the", "dog"], label=0, author="A", book_id=1)
    vector = excerpt_feature_vector(excerpt, function_words=["the", "a"])
    assert vector == [0.5, 0.0]  # "the" appears 2/4 times, "a" appears 0 times


def test_excerpt_feature_vector_handles_empty_tokens():
    excerpt = Excerpt(tokens=[], label=0, author="A", book_id=1)
    vector = excerpt_feature_vector(excerpt, function_words=["the"])
    assert vector == [0.0]


def test_build_feature_matrix_shapes_match_excerpts_and_function_words():
    excerpts = [
        Excerpt(tokens=["the", "cat"], label=0, author="A", book_id=1),
        Excerpt(tokens=["a", "dog", "the"], label=1, author="B", book_id=2),
    ]
    function_words = ["the", "a", "of"]
    X, y = build_feature_matrix(excerpts, function_words)
    assert len(X) == 2
    assert all(len(row) == 3 for row in X)
    assert y == [0, 1]


def test_char_ngrams_sliding_window():
    assert char_ngrams("abcde", 3) == ["abc", "bcd", "cde"]


def test_char_ngrams_shorter_than_n_returns_empty():
    assert char_ngrams("ab", 3) == []


def test_select_char_ngrams_picks_most_frequent_first():
    counts = {"the": 100, "he ": 80, "xyz": 2}
    assert select_char_ngrams(counts, top_n=2) == ["the", "he "]


def test_excerpt_char_ngram_vector_is_relative_frequency():
    # rejoined text is "aaa bbb" (7 chars); n=1 grams: a,a,a, ,b,b,b -> 7 total
    excerpt = Excerpt(tokens=["aaa", "bbb"], label=0, author="A", book_id=1)
    vector = excerpt_char_ngram_vector(excerpt, ngrams=["a", "b", "z"], n=1)
    assert vector == [3 / 7, 3 / 7, 0.0]
