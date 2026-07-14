from pathlib import Path

import yaml

from authorship.cv.plan import plan_fold
from authorship.cv.report import summarize_cv
from authorship.cv.runner import run_cross_validation


def _write_processed(processed_dir: Path, slug: str, book_id: int, word_count: int) -> None:
    path = processed_dir / slug / f"{book_id}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(" ".join([f"{slug}word"] * word_count), encoding="utf-8")


def _authors_cfg():
    return {
        "min_train_words": 100,
        "authors": [
            {
                "name": "Rich Author",
                "slug": "rich",
                # 4 candidates for dev rotation (1, 2, 3, 4), test_work=5
                "works": [
                    {"book_id": 1, "title": "W1"},
                    {"book_id": 2, "title": "W2"},
                    {"book_id": 3, "title": "W3"},
                    {"book_id": 4, "title": "W4"},
                    {"book_id": 5, "title": "Test"},
                ],
                "dev_work": 1,
                "test_work": 5,
            },
            {
                "name": "Scarce Author",
                "slug": "scarce",
                # Only 2 candidates (1, 2); rotating either one down to
                # nothing violates the floor since each work alone is small.
                "works": [
                    {"book_id": 1, "title": "W1"},
                    {"book_id": 2, "title": "W2"},
                    {"book_id": 3, "title": "Test"},
                ],
                "dev_work": 1,
                "test_work": 3,
            },
        ],
    }


def test_plan_fold_never_selects_test_work_as_candidate(tmp_path):
    processed_dir = tmp_path / "processed"
    for book_id in [1, 2, 3, 4, 5]:
        _write_processed(processed_dir, "rich", book_id, 200)
    for book_id in [1, 2, 3]:
        _write_processed(processed_dir, "scarce", book_id, 200)

    for fold_index in range(6):
        _, decisions = plan_fold(_authors_cfg(), processed_dir, fold_index, min_train_words=1)
        assert decisions["Rich Author"]["dev_work_used"] != 5


def test_plan_fold_cycles_through_candidates(tmp_path):
    processed_dir = tmp_path / "processed"
    for book_id in [1, 2, 3, 4, 5]:
        _write_processed(processed_dir, "rich", book_id, 200)
        _write_processed(processed_dir, "scarce", book_id, 200) if book_id <= 3 else None

    seen = set()
    for fold_index in range(4):
        _, decisions = plan_fold(_authors_cfg(), processed_dir, fold_index, min_train_words=1)
        seen.add(decisions["Rich Author"]["dev_work_used"])
        assert decisions["Rich Author"]["rotated"] is True
    assert seen == {1, 2, 3, 4}  # all 4 candidates visited across 4 folds


def test_plan_fold_falls_back_when_rotation_would_violate_floor(tmp_path):
    processed_dir = tmp_path / "processed"
    # Scarce Author: works 1 and 2 are 60 words each; test_work=3.
    # Rotating dev to work 2 leaves only work 1 (60 words) for training,
    # below a 100-word floor -> must fall back to the original dev_work.
    _write_processed(processed_dir, "scarce", 1, 60)
    _write_processed(processed_dir, "scarce", 2, 60)
    _write_processed(processed_dir, "scarce", 3, 60)
    for book_id in [1, 2, 3, 4, 5]:
        _write_processed(processed_dir, "rich", book_id, 200)

    _, decisions = plan_fold(_authors_cfg(), processed_dir, fold_index=1, min_train_words=100)
    decision = decisions["Scarce Author"]
    assert decision["rotated"] is False
    assert decision["dev_work_used"] == 1  # original dev_work, unchanged
    assert "below the" in decision["reason"]


def test_summarize_cv_excludes_fallback_folds_from_variance(tmp_path):
    fold_results = [
        {
            "fold_index": 0,
            "decisions": {"A": {"dev_work_used": 1, "rotated": True, "reason": "x"}},
            "per_author_dev_accuracy": {"A": 0.5},
        },
        {
            "fold_index": 1,
            "decisions": {"A": {"dev_work_used": 2, "rotated": True, "reason": "x"}},
            "per_author_dev_accuracy": {"A": 0.7},
        },
        {
            "fold_index": 2,
            "decisions": {"A": {"dev_work_used": 1, "rotated": False, "reason": "floor"}},
            "per_author_dev_accuracy": {"A": 0.5},
        },
    ]
    report = summarize_cv(fold_results)
    assert "n=2" in report  # only the 2 rotated folds count toward variance
    assert "fallback" in report
    assert "rotated" in report


def _make_cv_project(tmp_path):
    processed_dir = tmp_path / "processed"
    authors = [
        {
            "name": "Author A",
            "slug": "authora",
            "works": [
                {"book_id": 1, "title": "Train1"},
                {"book_id": 2, "title": "Train2"},
                {"book_id": 3, "title": "Test"},
            ],
            "dev_work": 1,
            "test_work": 3,
        },
        {
            "name": "Author B",
            "slug": "authorb",
            "works": [
                {"book_id": 1, "title": "Train1"},
                {"book_id": 2, "title": "Train2"},
                {"book_id": 3, "title": "Test"},
            ],
            "dev_work": 1,
            "test_work": 3,
        },
    ]
    for author in authors:
        for work in author["works"]:
            path = processed_dir / author["slug"] / f"{work['book_id']}.txt"
            path.parent.mkdir(parents=True, exist_ok=True)
            word = f"{author['slug']}word"
            path.write_text(" ".join([word] * 40), encoding="utf-8")

    authors_cfg_path = tmp_path / "authors.yaml"
    authors_cfg_path.write_text(yaml.dump({"min_train_words": 1, "authors": authors}))

    training_cfg = {
        "seed": 1,
        "data": {
            "authors_config": str(authors_cfg_path),
            "processed_dir": str(processed_dir),
            "chunk_size_tokens": 10,
            "max_vocab_size": 100,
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
    return training_cfg_path


def test_run_cross_validation_end_to_end(tmp_path):
    training_cfg_path = _make_cv_project(tmp_path)
    work_dir = tmp_path / "cv_runs"

    fold_results = run_cross_validation(training_cfg_path, folds=2, work_dir=work_dir)

    assert len(fold_results) == 2
    for fold in fold_results:
        assert set(fold["decisions"]) == {"Author A", "Author B"}
        assert fold["per_author_dev_accuracy"]

    snapshots_dir = tmp_path / "snapshots"
    assert list(snapshots_dir.glob("cv_fold0_epoch*"))
    assert list(snapshots_dir.glob("cv_fold1_epoch*"))

    report = summarize_cv(fold_results)
    assert "Author A" in report and "Author B" in report


def test_run_cross_validation_baseline_model_type(tmp_path):
    training_cfg_path = _make_cv_project(tmp_path)
    work_dir = tmp_path / "cv_runs"

    fold_results = run_cross_validation(
        training_cfg_path, folds=2, work_dir=work_dir, model_type="baseline", top_n_features=10
    )

    assert len(fold_results) == 2
    for fold in fold_results:
        assert set(fold["decisions"]) == {"Author A", "Author B"}
        assert set(fold["per_author_dev_accuracy"]) == {"Author A", "Author B"}

    assert list((work_dir / "fold0" / "baseline_runs" / "cv_fold0").glob("model.joblib"))


def test_run_cross_validation_delta_model_type(tmp_path):
    training_cfg_path = _make_cv_project(tmp_path)
    work_dir = tmp_path / "cv_runs"

    fold_results = run_cross_validation(
        training_cfg_path,
        folds=2,
        work_dir=work_dir,
        model_type="delta_function_words",
        top_n_features=10,
    )

    assert len(fold_results) == 2
    for fold in fold_results:
        assert set(fold["per_author_dev_accuracy"]) == {"Author A", "Author B"}

    assert list((work_dir / "fold0" / "baseline_runs" / "cv_fold0").glob("profiles.json"))
