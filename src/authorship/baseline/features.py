"""Classical stylometric feature extraction: relative-frequency vectors
over the most globally frequent tokens in the training corpus -- a free,
dependency-light stand-in for a function-word list (no stopword library
needed). Punctuation tokens fall out of this automatically, since
`tokenize()` already keeps them as first-class tokens, so sentence-
boundary/punctuation-rate signal comes along for free.

This deliberately excludes rare content words and proper nouns, which
`analysis/vocab_overlap.py` (journal section 11.1) found the neural model
leans on heavily instead of transferable style. Uses the exact same
top-N-most-frequent-token mechanism that module already uses to
*exclude* probable function words -- here it's the *entire* feature
space instead.
"""

from __future__ import annotations

from authorship.data.dataset import Excerpt


def _top_n_by_frequency(counts: dict[str, int], top_n: int) -> list[str]:
    return [item for item, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]]


def select_function_words(counts: dict[str, int], top_n: int = 150) -> list[str]:
    return _top_n_by_frequency(counts, top_n)


def excerpt_feature_vector(excerpt: Excerpt, function_words: list[str]) -> list[float]:
    total = len(excerpt.tokens) or 1
    counts: dict[str, int] = {}
    for tok in excerpt.tokens:
        counts[tok] = counts.get(tok, 0) + 1
    return [counts.get(word, 0) / total for word in function_words]


def build_feature_matrix(
    excerpts: list[Excerpt], function_words: list[str], include_heuristic: bool = False
) -> tuple[list[list[float]], list[int]]:
    if include_heuristic:
        from authorship.baseline.heuristics import heuristic_feature_vector

        X = [
            excerpt_feature_vector(e, function_words) + heuristic_feature_vector(e)
            for e in excerpts
        ]
    else:
        X = [excerpt_feature_vector(e, function_words) for e in excerpts]
    y = [e.label for e in excerpts]
    return X, y


# --- Character n-grams -----------------------------------------------------
# Computed from the rejoined, lowercased excerpt tokens (`" ".join(tokens)`),
# not the original raw text -- deliberately reuses the existing Excerpt/
# build_excerpts pipeline unchanged, at the honest cost of losing original
# casing and exact inter-word whitespace. Captures spelling/morphology/
# punctuation-adjacency patterns that whole-word function-word frequency
# misses -- the classic complementary feature set to `select_function_words`
# above, and the traditional pairing with Burrows' Delta (`baseline/delta.py`).


def char_ngrams(text: str, n: int) -> list[str]:
    return [text[i : i + n] for i in range(len(text) - n + 1)]


def select_char_ngrams(counts: dict[str, int], top_n: int = 200) -> list[str]:
    return _top_n_by_frequency(counts, top_n)


def excerpt_char_ngram_vector(excerpt: Excerpt, ngrams: list[str], n: int) -> list[float]:
    text = " ".join(excerpt.tokens)
    grams = char_ngrams(text, n)
    total = len(grams) or 1
    counts: dict[str, int] = {}
    for gram in grams:
        counts[gram] = counts.get(gram, 0) + 1
    return [counts.get(gram, 0) / total for gram in ngrams]
