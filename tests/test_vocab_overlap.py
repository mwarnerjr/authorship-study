import yaml

from authorship.analysis.vocab_overlap import (
    author_distinctive_vocab,
    correlate_overlap_with_accuracy,
    dev_shortcut_breakdown,
    pearson_correlation,
    vocab_overlap_report,
)
from authorship.train.loop import run_training


def _write_work(processed_dir, slug, book_id, text):
    path = processed_dir / slug / f"{book_id}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _authors_cfg():
    return {
        "min_train_words": 1,
        "authors": [
            {
                "name": "Author A",
                "slug": "authora",
                "works": [
                    {"book_id": 1, "title": "A Train"},
                    {"book_id": 2, "title": "A Dev"},
                    {"book_id": 3, "title": "A Test"},
                ],
                "dev_work": 2,
                "test_work": 3,
            },
            {
                "name": "Author B",
                "slug": "authorb",
                "works": [
                    {"book_id": 1, "title": "B Train"},
                    {"book_id": 2, "title": "B Dev"},
                    {"book_id": 3, "title": "B Test"},
                ],
                "dev_work": 2,
                "test_work": 3,
            },
        ],
    }


def test_author_distinctive_vocab_finds_planted_signature_word(tmp_path):
    processed_dir = tmp_path / "processed"
    common = "the and of a to " * 40  # shared filler, should get excluded as globally frequent
    _write_work(processed_dir, "authora", 1, common + "zzzsignaturea " * 20)
    _write_work(processed_dir, "authora", 2, "irrelevant dev text " * 10)
    _write_work(processed_dir, "authora", 3, "irrelevant test text " * 10)
    _write_work(processed_dir, "authorb", 1, common + "zzzsignatureb " * 20)
    _write_work(processed_dir, "authorb", 2, "irrelevant dev text " * 10)
    _write_work(processed_dir, "authorb", 3, "irrelevant test text " * 10)

    distinctive = author_distinctive_vocab(
        _authors_cfg(), processed_dir, top_k=5, min_count=3, exclude_top_n_global=3
    )
    assert "zzzsignaturea" in distinctive["Author A"]
    assert "zzzsignaturea" not in distinctive["Author B"]
    assert "zzzsignatureb" in distinctive["Author B"]
    assert "zzzsignatureb" not in distinctive["Author A"]


def test_vocab_overlap_report_measures_reappearance_in_held_out_work(tmp_path):
    processed_dir = tmp_path / "processed"
    _write_work(processed_dir, "authora", 1, "zzzsignaturea " * 20)
    _write_work(processed_dir, "authora", 2, "zzzsignaturea appears in dev too")
    _write_work(processed_dir, "authora", 3, "no shared vocabulary here at all")
    _write_work(processed_dir, "authorb", 1, "zzzsignatureb " * 20)
    _write_work(processed_dir, "authorb", 2, "nothing in common with training")
    _write_work(processed_dir, "authorb", 3, "nothing in common with training either")

    distinctive = {"Author A": ["zzzsignaturea"], "Author B": ["zzzsignatureb"]}
    rows = vocab_overlap_report(_authors_cfg(), processed_dir, distinctive)
    by_author = {r["author"]: r for r in rows}

    assert by_author["Author A"]["dev_overlap_frac"] == 1.0
    assert by_author["Author A"]["test_overlap_frac"] == 0.0
    assert by_author["Author B"]["dev_overlap_frac"] == 0.0
    assert by_author["Author B"]["test_overlap_frac"] == 0.0


def test_pearson_correlation_perfect_positive_and_negative():
    assert pearson_correlation([1, 2, 3], [1, 2, 3]) == 1.0
    assert pearson_correlation([1, 2, 3], [3, 2, 1]) == -1.0
    assert pearson_correlation([1, 2], [5, 5]) is None  # zero variance
    assert pearson_correlation([1], [1]) is None  # too few points


def test_correlate_overlap_with_accuracy_skips_missing_authors():
    rows = [
        {"author": "A", "test_overlap_frac": 0.9},
        {"author": "B", "test_overlap_frac": 0.1},
        {"author": "C", "test_overlap_frac": 0.5},
    ]
    accuracy = {"A": 0.9, "B": 0.1}  # C missing on purpose
    result = correlate_overlap_with_accuracy(rows, accuracy)
    assert result["n"] == 2
    assert result["r"] == 1.0


def test_dev_shortcut_breakdown_splits_by_token_presence(tmp_path):
    processed_dir = tmp_path / "processed"
    # Training text has a strong signature word; dev text mixes excerpts that
    # do and don't contain it, so the split has both buckets populated.
    _write_work(processed_dir, "authora", 1, "zzzsignaturea filler word " * 30)
    _write_work(
        processed_dir,
        "authora",
        2,
        ("zzzsignaturea common word " * 15) + ("plain filler text only " * 15),
    )
    _write_work(processed_dir, "authora", 3, "plain filler text only " * 15)
    _write_work(processed_dir, "authorb", 1, "zzzsignatureb filler word " * 30)
    _write_work(
        processed_dir,
        "authorb",
        2,
        ("zzzsignatureb common word " * 15) + ("plain filler text only " * 15),
    )
    _write_work(processed_dir, "authorb", 3, "plain filler text only " * 15)

    authors_cfg_path = tmp_path / "authors.yaml"
    authors_cfg_path.write_text(yaml.dump(_authors_cfg()))

    training_cfg = {
        "seed": 1,
        "data": {
            "authors_config": str(authors_cfg_path),
            "processed_dir": str(processed_dir),
            "chunk_size_tokens": 5,
            "max_vocab_size": 200,
            "val_fraction": 0.2,
        },
        "model": {
            "d_model": 16,
            "nhead": 2,
            "num_layers": 1,
            "dim_feedforward": 32,
            "dropout": 0.0,
            "max_seq_len": 10,
        },
        "train": {
            "batch_size": 4,
            "epochs": 1,
            "learning_rate": 0.001,
            "weight_decay": 0.0,
            "snapshot_every_n_epochs": 1,
            "snapshots_dir": str(tmp_path / "snapshots"),
        },
    }
    training_cfg_path = tmp_path / "training.yaml"
    training_cfg_path.write_text(yaml.dump(training_cfg))

    snapshots_dir = run_training(training_cfg_path, run_id="testrun")
    (snapshot_dir,) = snapshots_dir.glob("testrun_epoch001_*")

    distinctive = {"Author A": ["zzzsignaturea"], "Author B": ["zzzsignatureb"]}
    authors_cfg = yaml.safe_load(authors_cfg_path.read_text())
    rows = dev_shortcut_breakdown(
        authors_cfg, processed_dir, 5, distinctive, training_cfg_path, snapshot_dir
    )

    by_author = {r["author"]: r for r in rows}
    assert set(by_author) == {"Author A", "Author B"}
    for row in rows:
        assert row["n_with_shortcut_token"] > 0
        assert row["n_without_shortcut_token"] > 0
