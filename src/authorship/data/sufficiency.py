"""Word-count sufficiency gate for the training corpus.

Guards against an author whose training-work word count is too small to
learn a reliable style signature from. Motivated by a real case: Edgar
Allan Poe's original 3 short stories totaled ~9,400 training words, ~10x
less than the next-smallest author (~86,000), which plausibly explains
his 0% held-out test accuracy in the first full training run. See
`min_train_words` in configs/authors.yaml.
"""

from __future__ import annotations

from pathlib import Path


def _processed_path(processed_dir: Path, slug: str, book_id: int) -> Path:
    return Path(processed_dir) / slug / f"{book_id}.txt"


def training_word_count_for(
    author: dict, processed_dir: Path, excluded_book_ids: set[int]
) -> int:
    """Word count across an author's works, excluding an arbitrary set of
    book_ids. General primitive behind `author_train_word_count` (which
    excludes dev_work/test_work) and reused by validation-cycling fold
    planning (which excludes whatever work a given fold rotates in as
    dev, plus test_work)."""
    total = 0
    for work in author["works"]:
        if work["book_id"] in excluded_book_ids:
            continue
        text = _processed_path(processed_dir, author["slug"], work["book_id"]).read_text(
            encoding="utf-8"
        )
        total += len(text.split())
    return total


def author_train_word_count(author: dict, processed_dir: Path) -> int:
    """Word count across an author's works, excluding the held-out dev_work
    and test_work (neither may contribute to training)."""
    return training_word_count_for(
        author, processed_dir, {author["dev_work"], author["test_work"]}
    )


def check_sufficiency(authors_cfg: dict, processed_dir: Path) -> list[str]:
    """Return human-readable problems; an empty list means every author clears the floor."""
    min_words = authors_cfg["min_train_words"]
    problems = []
    for author in authors_cfg["authors"]:
        count = author_train_word_count(author, processed_dir)
        if count < min_words:
            problems.append(
                f"{author['name']}: {count:,} training words < {min_words:,} minimum "
                f"-- add another work in configs/authors.yaml"
            )
    return problems
