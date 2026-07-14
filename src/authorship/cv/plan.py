"""Leave-one-work-out-style validation cycling: pure fold-planning logic.

For each author, rotates which non-test work plays the dev_work role
across folds, so per-author dev accuracy becomes a distribution instead
of a single noisy sample from one arbitrarily-chosen held-out book.
`test_work` is never a rotation candidate -- see
docs/project-journal.md section 9 for why it stays touched exactly once.

The floor always wins: if rotating a fold's dev pick would drop an
author's training pool below min_train_words, that fold falls back to
the author's original dev_work assignment instead, and the fallback is
recorded, never hidden.
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

from authorship.data.sufficiency import training_word_count_for


def _candidates(author: dict) -> list[int]:
    """Non-test_work book_ids, sorted for a deterministic rotation order."""
    return sorted(w["book_id"] for w in author["works"] if w["book_id"] != author["test_work"])


def plan_fold(
    authors_cfg: dict, processed_dir: Path, fold_index: int, min_train_words: int
) -> tuple[dict, dict]:
    """Return (derived_authors_cfg, decisions).

    derived_authors_cfg is authors_cfg with each author's dev_work
    reassigned per this fold's rotation (or left at its original value on
    a floor-violation fallback). decisions maps author name to
    {"dev_work_used": book_id, "rotated": bool, "reason": str}.
    """
    derived = copy.deepcopy(authors_cfg)
    decisions: dict[str, dict] = {}

    for author in derived["authors"]:
        candidates = _candidates(author)
        proposed_dev = candidates[fold_index % len(candidates)]
        excluded = {proposed_dev, author["test_work"]}
        word_count = training_word_count_for(author, processed_dir, excluded)

        if word_count < min_train_words:
            decisions[author["name"]] = {
                "dev_work_used": author["dev_work"],
                "rotated": False,
                "reason": (
                    f"candidate dev_work {proposed_dev} would leave {word_count:,} training "
                    f"words, below the {min_train_words:,} floor -- kept original dev_work"
                ),
            }
        else:
            author["dev_work"] = proposed_dev
            decisions[author["name"]] = {
                "dev_work_used": proposed_dev,
                "rotated": True,
                "reason": f"rotated to candidate {fold_index % len(candidates) + 1}/{len(candidates)}",
            }

    return derived, decisions


def dump_authors_config(cfg: dict, path: Path) -> None:
    Path(path).write_text(yaml.dump(cfg))
