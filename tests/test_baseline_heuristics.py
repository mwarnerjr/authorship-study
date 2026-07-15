import pytest

from authorship.baseline.heuristics import (
    HEURISTIC_FEATURE_NAMES,
    heuristic_feature_vector,
    sentence_lengths,
)
from authorship.data.dataset import Excerpt


def test_sentence_lengths_splits_on_sentence_enders():
    tokens = ["the", "cat", "sat", ".", "it", "ran", "!"]
    assert sentence_lengths(tokens) == [4, 3]


def test_sentence_lengths_keeps_trailing_fragment_without_closer():
    tokens = ["the", "."]
    # "the ." (2 tokens, one sentence) then a truncated fragment with no
    # closing punctuation -- still counted, not dropped.
    tokens += ["it", "ran"]
    assert sentence_lengths(tokens) == [2, 2]


def test_sentence_lengths_empty_tokens():
    assert sentence_lengths([]) == []


def test_heuristic_feature_vector_empty_excerpt_is_all_zeros():
    excerpt = Excerpt(tokens=[], label=0, author="A", book_id=1)
    assert heuristic_feature_vector(excerpt) == [0.0] * len(HEURISTIC_FEATURE_NAMES)


def test_heuristic_feature_vector_basic_values():
    tokens = ["the", "cat", "sat", ".", "the", "dog", "ran", "."]
    excerpt = Excerpt(tokens=tokens, label=0, author="A", book_id=1)
    vector = heuristic_feature_vector(excerpt)
    assert vector == pytest.approx([4.0, 0.0, 5 / 6, 3.0, 0.0, 0.0, 0.0])


def test_heuristic_feature_vector_punctuation_ratios():
    tokens = ["hi", ",", "there", "?", "!"]
    excerpt = Excerpt(tokens=tokens, label=0, author="A", book_id=1)
    vector = heuristic_feature_vector(excerpt)
    assert vector == pytest.approx([2.5, 1.5, 1.0, 3.5, 0.2, 0.2, 0.2])


def test_heuristic_feature_vector_length_matches_feature_names():
    excerpt = Excerpt(tokens=["a", "."], label=0, author="A", book_id=1)
    assert len(heuristic_feature_vector(excerpt)) == len(HEURISTIC_FEATURE_NAMES)
