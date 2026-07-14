from pathlib import Path

from authorship.data.capping import capped_work_limits, capping_report
from authorship.data.dataset import build_excerpts


def _write_processed(processed_dir: Path, slug: str, book_id: int, word_count: int) -> None:
    path = processed_dir / slug / f"{book_id}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(" ".join(["word"] * word_count), encoding="utf-8")


def _authors_cfg():
    return {
        "min_train_words": 500,
        "authors": [
            {
                "name": "Balanced Author",
                "slug": "balanced",
                "works": [
                    {"book_id": 1, "title": "Long"},
                    {"book_id": 2, "title": "Short"},
                    {"book_id": 3, "title": "Dev"},
                    {"book_id": 4, "title": "Test"},
                ],
                "dev_work": 3,
                "test_work": 4,
            },
            {
                "name": "Scarce Author",
                "slug": "scarce",
                "works": [
                    {"book_id": 1, "title": "Only Training Work"},
                    {"book_id": 2, "title": "Dev"},
                    {"book_id": 3, "title": "Test"},
                ],
                "dev_work": 2,
                "test_work": 3,
            },
        ],
    }


def _write_corpus(processed_dir: Path) -> None:
    _write_processed(processed_dir, "balanced", 1, 1000)  # long training work
    _write_processed(processed_dir, "balanced", 2, 100)  # short training work
    _write_processed(processed_dir, "balanced", 3, 100)  # dev
    _write_processed(processed_dir, "balanced", 4, 100)  # test
    _write_processed(processed_dir, "scarce", 1, 600)  # sole training work
    _write_processed(processed_dir, "scarce", 2, 100)  # dev
    _write_processed(processed_dir, "scarce", 3, 100)  # test


def test_capped_work_limits_caps_the_long_work(tmp_path):
    processed_dir = tmp_path / "processed"
    _write_corpus(processed_dir)

    limits = capped_work_limits(
        _authors_cfg(), processed_dir, chunk_size=10, max_excerpts_per_work=20, min_train_words=5
    )
    assert limits["Balanced Author"]["capped"] is True
    assert limits["Balanced Author"]["limit"] == 20


def test_capped_work_limits_exempts_single_training_work_author(tmp_path):
    processed_dir = tmp_path / "processed"
    _write_corpus(processed_dir)

    limits = capped_work_limits(
        _authors_cfg(), processed_dir, chunk_size=10, max_excerpts_per_work=20, min_train_words=5
    )
    assert limits["Scarce Author"]["capped"] is False
    assert "only 1 training work" in limits["Scarce Author"]["reason"]


def test_capped_work_limits_exempts_author_who_would_fall_below_floor(tmp_path):
    processed_dir = tmp_path / "processed"
    _write_corpus(processed_dir)

    # A brutal cap (2 excerpts/work) would drop Balanced Author's total
    # training words well under a high floor -- must be exempted, not capped.
    limits = capped_work_limits(
        _authors_cfg(),
        processed_dir,
        chunk_size=10,
        max_excerpts_per_work=2,
        min_train_words=1000,
    )
    assert limits["Balanced Author"]["capped"] is False
    assert "below the" in limits["Balanced Author"]["reason"]


def test_capping_report_lists_every_author():
    limits = {
        "A": {"capped": True, "limit": 20, "reason": "2 of 3 training works exceed the cap"},
        "B": {"capped": False, "limit": None, "reason": "only 1 training work -- nothing to balance, left uncapped"},
    }
    lines = capping_report(limits)
    assert len(lines) == 2
    assert any("A" in line and "capped at 20" in line for line in lines)
    assert any("B" in line and "NOT capped" in line for line in lines)


def test_build_excerpts_applies_cap_deterministically_and_leaves_dev_test_untouched(tmp_path):
    processed_dir = tmp_path / "processed"
    _write_corpus(processed_dir)
    cfg = _authors_cfg()

    uncapped = build_excerpts(cfg, processed_dir, chunk_size=10)
    capped_a = build_excerpts(
        cfg, processed_dir, chunk_size=10, max_excerpts_per_work=20, min_train_words=5, seed=42
    )
    capped_b = build_excerpts(
        cfg, processed_dir, chunk_size=10, max_excerpts_per_work=20, min_train_words=5, seed=42
    )

    # Balanced Author's long training work (100 excerpts) gets capped to 20;
    # Scarce Author's sole training work is exempt and stays uncapped.
    balanced_trainval_uncapped = [e for e in uncapped[0] if e.author == "Balanced Author"]
    balanced_trainval_capped = [e for e in capped_a[0] if e.author == "Balanced Author"]
    scarce_trainval_uncapped = [e for e in uncapped[0] if e.author == "Scarce Author"]
    scarce_trainval_capped = [e for e in capped_a[0] if e.author == "Scarce Author"]

    assert len(balanced_trainval_uncapped) > len(balanced_trainval_capped)
    assert len(scarce_trainval_uncapped) == len(scarce_trainval_capped)

    # Same seed -> identical capped selection (determinism).
    assert [e.tokens for e in capped_a[0]] == [e.tokens for e in capped_b[0]]

    # dev/test buckets are byte-identical regardless of capping.
    assert [e.tokens for e in uncapped[1]] == [e.tokens for e in capped_a[1]]
    assert [e.tokens for e in uncapped[2]] == [e.tokens for e in capped_a[2]]
