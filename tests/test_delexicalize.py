import json

import yaml

from authorship.data.delexicalize import (
    SHORTCUT_PLACEHOLDER,
    build_shortcut_vocab,
    delexicalize_tokens,
)
from authorship.data.dataset import build_excerpts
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


def test_delexicalize_tokens_masks_only_shortcut_vocab():
    tokens = ["the", "quick", "zzzsignaturea", "fox", "jumps"]
    shortcut_vocab = {"zzzsignaturea", "unrelated"}
    result = delexicalize_tokens(tokens, shortcut_vocab)
    assert result == ["the", "quick", SHORTCUT_PLACEHOLDER, "fox", "jumps"]


def test_delexicalize_tokens_no_op_when_vocab_empty():
    tokens = ["a", "b", "c"]
    assert delexicalize_tokens(tokens, set()) == tokens


def test_build_shortcut_vocab_unions_all_authors_distinctive_tokens(tmp_path):
    processed_dir = tmp_path / "processed"
    common = "the and of a to " * 40
    _write_work(processed_dir, "authora", 1, common + "zzzsignaturea " * 20)
    _write_work(processed_dir, "authora", 2, "irrelevant dev text " * 10)
    _write_work(processed_dir, "authora", 3, "irrelevant test text " * 10)
    _write_work(processed_dir, "authorb", 1, common + "zzzsignatureb " * 20)
    _write_work(processed_dir, "authorb", 2, "irrelevant dev text " * 10)
    _write_work(processed_dir, "authorb", 3, "irrelevant test text " * 10)

    vocab = build_shortcut_vocab(
        _authors_cfg(), processed_dir, top_k=5, min_count=3, exclude_top_n_global=3
    )
    assert "zzzsignaturea" in vocab
    assert "zzzsignatureb" in vocab


def test_build_excerpts_delexicalizes_train_dev_test_uniformly(tmp_path):
    processed_dir = tmp_path / "processed"
    _write_work(processed_dir, "authora", 1, "zzzsignaturea filler word " * 20)
    _write_work(processed_dir, "authora", 2, "zzzsignaturea also appears in dev " * 20)
    _write_work(processed_dir, "authora", 3, "zzzsignaturea also appears in test " * 20)
    _write_work(processed_dir, "authorb", 1, "zzzsignatureb filler word " * 20)
    _write_work(processed_dir, "authorb", 2, "irrelevant dev text " * 20)
    _write_work(processed_dir, "authorb", 3, "irrelevant test text " * 20)

    shortcut_vocab = {"zzzsignaturea", "zzzsignatureb"}
    trainval, dev, test, _label_names = build_excerpts(
        _authors_cfg(), processed_dir, chunk_size=5, shortcut_vocab=shortcut_vocab
    )

    for excerpt in trainval + dev + test:
        assert "zzzsignaturea" not in excerpt.tokens
        assert "zzzsignatureb" not in excerpt.tokens

    assert any(SHORTCUT_PLACEHOLDER in excerpt.tokens for excerpt in trainval)
    assert any(SHORTCUT_PLACEHOLDER in excerpt.tokens for excerpt in dev)
    assert any(SHORTCUT_PLACEHOLDER in excerpt.tokens for excerpt in test)


def test_build_excerpts_shortcut_vocab_none_is_unaffected(tmp_path):
    processed_dir = tmp_path / "processed"
    _write_work(processed_dir, "authora", 1, "zzzsignaturea filler word " * 20)
    _write_work(processed_dir, "authora", 2, "dev text " * 20)
    _write_work(processed_dir, "authora", 3, "test text " * 20)
    _write_work(processed_dir, "authorb", 1, "zzzsignatureb filler word " * 20)
    _write_work(processed_dir, "authorb", 2, "dev text " * 20)
    _write_work(processed_dir, "authorb", 3, "test text " * 20)

    trainval, _dev, _test, _label_names = build_excerpts(
        _authors_cfg(), processed_dir, chunk_size=5
    )
    assert any("zzzsignaturea" in excerpt.tokens for excerpt in trainval)


def test_run_training_with_delexicalize_flag_records_hparams(tmp_path):
    processed_dir = tmp_path / "processed"
    common = "the and of a to " * 20
    _write_work(processed_dir, "authora", 1, common + "zzzsignaturea " * 20)
    _write_work(processed_dir, "authora", 2, "irrelevant dev text " * 15)
    _write_work(processed_dir, "authora", 3, "irrelevant test text " * 15)
    _write_work(processed_dir, "authorb", 1, common + "zzzsignatureb " * 20)
    _write_work(processed_dir, "authorb", 2, "irrelevant dev text " * 15)
    _write_work(processed_dir, "authorb", 3, "irrelevant test text " * 15)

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
            "delexicalize": True,
            "delexicalize_top_k": 5,
            "delexicalize_min_count": 3,
            "delexicalize_exclude_top_n_global": 3,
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

    snapshots_dir = run_training(training_cfg_path, run_id="delextest")
    (snapshot_dir,) = snapshots_dir.glob("delextest_epoch001_*")

    hparams = json.loads((snapshot_dir / "hparams.json").read_text())
    assert hparams["delexicalize"] is True
    assert hparams["shortcut_vocab_size"] > 0
