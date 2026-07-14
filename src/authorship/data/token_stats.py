"""Corpus-wide token counting over training-only text (excludes each
author's dev_work/test_work). Shared by the shortcut-learning diagnostic
(analysis/vocab_overlap.py), which uses these counts to find the most
globally frequent tokens and exclude them as probable function words,
and the classical stylometric baseline (baseline/features.py), which
uses that same top-N set as its entire feature space. Both need to agree
on what counts as "training data" and on tokenization -- extracted here
so neither duplicates the other's counting logic.
"""

from __future__ import annotations

from pathlib import Path

from authorship.data.dataset import tokenize


def _processed_path(processed_dir: Path, slug: str, book_id: int) -> Path:
    return Path(processed_dir) / slug / f"{book_id}.txt"


def training_tokens_by_author(authors_cfg: dict, processed_dir: Path) -> dict[str, list[str]]:
    """Per author, tokens from their training works only (excludes
    dev_work and test_work)."""
    result: dict[str, list[str]] = {}
    for author in authors_cfg["authors"]:
        held_out = {author["dev_work"], author["test_work"]}
        tokens: list[str] = []
        for work in author["works"]:
            if work["book_id"] in held_out:
                continue
            text = _processed_path(processed_dir, author["slug"], work["book_id"]).read_text(
                encoding="utf-8"
            )
            tokens.extend(tokenize(text))
        result[author["name"]] = tokens
    return result


def global_training_token_counts(authors_cfg: dict, processed_dir: Path) -> dict[str, int]:
    """Token counts summed across every author's training-only text."""
    global_counts: dict[str, int] = {}
    for tokens in training_tokens_by_author(authors_cfg, processed_dir).values():
        for tok in tokens:
            global_counts[tok] = global_counts.get(tok, 0) + 1
    return global_counts


def global_training_char_ngram_counts(
    authors_cfg: dict, processed_dir: Path, n: int
) -> dict[str, int]:
    """Character n-gram counts summed across every author's training-only
    text. Built from the same rejoined, lowercased tokens the excerpt-level
    vectorizer uses (`baseline/features.py::excerpt_char_ngram_vector`), so
    the global vocabulary and any one excerpt's counts are computed the
    same way."""
    from authorship.baseline.features import char_ngrams  # local: avoid import cycle

    global_counts: dict[str, int] = {}
    for tokens in training_tokens_by_author(authors_cfg, processed_dir).values():
        text = " ".join(tokens)
        for gram in char_ngrams(text, n):
            global_counts[gram] = global_counts.get(gram, 0) + 1
    return global_counts
