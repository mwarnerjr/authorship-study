"""Masks known shortcut tokens (proper nouns, invented words, recurring
character/place names -- journal §11.1) with a single placeholder,
forcing the model to rely on remaining tokens (function words, ordinary
content words, punctuation) instead of book-specific entities.

This is deliberately narrower than textbook POS-based delexicalization:
`dataset.tokenize()` already lowercases every token before it reaches an
Excerpt, so capitalization-based proper-noun detection isn't available
post-tokenization, and adding a POS tagger would mean a new NLP
dependency. Instead this reuses the project's own already-validated,
training-only-safe distinctive-vocabulary diagnostic
(`analysis.vocab_overlap.author_distinctive_vocab`) as the direct
definition of "shortcut token" -- the exact tokens that diagnostic found
were mostly proper nouns and recurring names.
"""

from __future__ import annotations

from pathlib import Path

SHORTCUT_PLACEHOLDER = "<shortcut>"


def delexicalize_tokens(tokens: list[str], shortcut_vocab: set[str]) -> list[str]:
    return [SHORTCUT_PLACEHOLDER if tok in shortcut_vocab else tok for tok in tokens]


def build_shortcut_vocab(
    authors_cfg: dict,
    processed_dir: Path,
    top_k: int = 200,
    min_count: int = 5,
    exclude_top_n_global: int = 150,
) -> set[str]:
    """Union of every author's training-only distinctive vocabulary --
    computed once from training text, applied uniformly to train/dev/test
    excerpts alike (see dataset.build_excerpts), so masking never depends
    on an excerpt's own label at evaluation time."""
    from authorship.analysis.vocab_overlap import author_distinctive_vocab

    distinctive = author_distinctive_vocab(
        authors_cfg,
        processed_dir,
        top_k=top_k,
        min_count=min_count,
        exclude_top_n_global=exclude_top_n_global,
    )
    vocab: set[str] = set()
    for tokens in distinctive.values():
        vocab.update(tokens)
    return vocab
