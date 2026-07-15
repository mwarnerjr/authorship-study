"""Rule-based stylistic heuristic features -- sentence-length
distribution, lexical diversity, and punctuation rates -- layered onto
the function-word baseline as an independent ablation (journal section
17.4/22). Computed entirely from `Excerpt.tokens`, the same input
`features.py` uses: `Excerpt` has no raw-text field (see
`data/dataset.py`), but sentence-ending punctuation ('.', '!', '?') is
already preserved as tokens by `tokenize()`, so sentence boundaries are
recoverable without threading raw text through the pipeline.
"""

from __future__ import annotations

import statistics

from authorship.data.dataset import Excerpt

SENTENCE_ENDERS = {".", "!", "?"}

HEURISTIC_FEATURE_NAMES = [
    "mean_sentence_length",
    "std_sentence_length",
    "type_token_ratio",
    "average_word_length",
    "comma_ratio",
    "question_ratio",
    "exclamation_ratio",
]


def sentence_lengths(tokens: list[str]) -> list[int]:
    """Token counts between sentence-ending punctuation tokens. A
    trailing run with no closing punctuation (e.g. a chunk boundary that
    truncates mid-sentence) still counts as one sentence rather than
    being dropped."""
    lengths = []
    current = 0
    for tok in tokens:
        current += 1
        if tok in SENTENCE_ENDERS:
            lengths.append(current)
            current = 0
    if current:
        lengths.append(current)
    return lengths


def heuristic_feature_vector(excerpt: Excerpt) -> list[float]:
    tokens = excerpt.tokens
    total = len(tokens)
    if total == 0:
        return [0.0] * len(HEURISTIC_FEATURE_NAMES)

    lengths = sentence_lengths(tokens)
    mean_len = statistics.fmean(lengths)
    std_len = statistics.pstdev(lengths) if len(lengths) > 1 else 0.0

    words = [t for t in tokens if t.isalpha()]
    type_token_ratio = (len(set(words)) / len(words)) if words else 0.0
    average_word_length = statistics.fmean(len(w) for w in words) if words else 0.0

    comma_ratio = tokens.count(",") / total
    question_ratio = tokens.count("?") / total
    exclamation_ratio = tokens.count("!") / total

    return [
        mean_len,
        std_len,
        type_token_ratio,
        average_word_length,
        comma_ratio,
        question_ratio,
        exclamation_ratio,
    ]
