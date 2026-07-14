"""Per-training-work excerpt capping: keeps a single long training work
from dominating an author's learned representation, without touching
whole-work holdout discipline. Capping only limits how many of a
training work's own excerpts get pooled into the training set --
dev_work/test_work buckets are never affected, by construction (see
`build_excerpts` in data/dataset.py).

The floor always wins: an author is exempted entirely (left uncapped)
rather than capped below `min_train_words`, and every exemption is
reported, never silently dropped.
"""

from __future__ import annotations

from pathlib import Path

from authorship.data.dataset import chunk_tokens, tokenize
from authorship.data.sufficiency import training_word_count_for


def _processed_path(processed_dir: Path, slug: str, book_id: int) -> Path:
    return Path(processed_dir) / slug / f"{book_id}.txt"


def _training_work_ids(author: dict) -> list[int]:
    held_out = {author["dev_work"], author["test_work"]}
    return [w["book_id"] for w in author["works"] if w["book_id"] not in held_out]


def capped_work_limits(
    authors_cfg: dict,
    processed_dir: Path,
    chunk_size: int,
    max_excerpts_per_work: int,
    min_train_words: int,
) -> dict[str, dict]:
    """Per author, whether/how to cap each training work's excerpt count.

    Returns {author_name: {"capped": bool, "limit": int | None, "reason": str}}.
    An author is exempted (capped=False, limit=None) if capping every
    training work at max_excerpts_per_work would drop their approximate
    post-cap word count (capped_excerpts * chunk_size) below
    min_train_words.
    """
    decisions: dict[str, dict] = {}
    for author in authors_cfg["authors"]:
        training_ids = _training_work_ids(author)
        if len(training_ids) <= 1:
            # Nothing to balance a single training work against -- capping
            # it would just discard data for no rebalancing benefit.
            decisions[author["name"]] = {
                "capped": False,
                "limit": None,
                "reason": "only 1 training work -- nothing to balance, left uncapped",
            }
            continue
        actual_counts = {}
        for book_id in training_ids:
            text = _processed_path(processed_dir, author["slug"], book_id).read_text(
                encoding="utf-8"
            )
            actual_counts[book_id] = len(chunk_tokens(tokenize(text), chunk_size))

        capped_excerpts = sum(min(n, max_excerpts_per_work) for n in actual_counts.values())
        approx_capped_words = capped_excerpts * chunk_size

        if approx_capped_words < min_train_words:
            actual_words = training_word_count_for(
                author, processed_dir, {author["dev_work"], author["test_work"]}
            )
            decisions[author["name"]] = {
                "capped": False,
                "limit": None,
                "reason": (
                    f"capping at {max_excerpts_per_work} excerpts/work would leave "
                    f"~{approx_capped_words:,} words, below the {min_train_words:,} floor "
                    f"(actual uncapped: {actual_words:,}) -- left uncapped"
                ),
            }
        else:
            n_over_cap = sum(1 for n in actual_counts.values() if n > max_excerpts_per_work)
            decisions[author["name"]] = {
                "capped": True,
                "limit": max_excerpts_per_work,
                "reason": f"{n_over_cap} of {len(training_ids)} training works exceed the cap",
            }
    return decisions


def capping_report(limits: dict[str, dict]) -> list[str]:
    """Human-readable lines -- every exemption is listed, never silently dropped."""
    lines = []
    for author_name, decision in limits.items():
        if decision["capped"]:
            lines.append(
                f"{author_name}: capped at {decision['limit']} excerpts/work -- {decision['reason']}"
            )
        else:
            lines.append(f"{author_name}: NOT capped -- {decision['reason']}")
    return lines
