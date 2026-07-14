import yaml

from authorship.analysis.work_level_eval import (
    baseline_dev_predictions,
    build_confusion_matrix,
    majority_vote_by_work,
    neural_dev_predictions,
    render_confusion_matrix,
)
from authorship.baseline.train import run_baseline_training
from authorship.data.dataset import Excerpt
from authorship.train.loop import run_training


def test_majority_vote_by_work_corrects_a_minority_of_wrong_excerpts():
    # Author A's work has 3 excerpts: 2 correctly predicted, 1 wrong --
    # majority vote should still land on the true author.
    excerpts = [
        Excerpt(tokens=[], label=0, author="Author A", book_id=1),
        Excerpt(tokens=[], label=0, author="Author A", book_id=1),
        Excerpt(tokens=[], label=0, author="Author A", book_id=1),
    ]
    preds = ["Author A", "Author A", "Author B"]
    result = majority_vote_by_work(excerpts, preds)
    assert result["n_works"] == 1
    assert result["work_level_accuracy"] == 1.0
    assert result["excerpt_level_accuracy"] == 2 / 3
    assert result["per_work"][0]["correct"] is True
    assert result["per_work"][0]["majority_prediction"] == "Author A"


def test_majority_vote_by_work_reports_a_genuinely_wrong_work():
    excerpts = [
        Excerpt(tokens=[], label=0, author="Author A", book_id=1),
        Excerpt(tokens=[], label=0, author="Author A", book_id=1),
    ]
    preds = ["Author B", "Author B"]
    result = majority_vote_by_work(excerpts, preds)
    assert result["work_level_accuracy"] == 0.0
    assert result["excerpt_level_accuracy"] == 0.0
    assert result["per_work"][0]["correct"] is False


def test_majority_vote_by_work_groups_multiple_authors_independently():
    excerpts = [
        Excerpt(tokens=[], label=0, author="Author A", book_id=1),
        Excerpt(tokens=[], label=0, author="Author A", book_id=1),
        Excerpt(tokens=[], label=1, author="Author B", book_id=2),
        Excerpt(tokens=[], label=1, author="Author B", book_id=2),
    ]
    preds = ["Author A", "Author A", "Author A", "Author B"]
    result = majority_vote_by_work(excerpts, preds)
    assert result["n_works"] == 2
    by_author = {row["author"]: row for row in result["per_work"]}
    assert by_author["Author A"]["correct"] is True
    assert by_author["Author B"]["correct"] is False  # majority pred was "Author A"
    assert result["excerpt_level_accuracy"] == 3 / 4


def test_majority_vote_by_work_raises_on_length_mismatch():
    excerpts = [Excerpt(tokens=[], label=0, author="Author A", book_id=1)]
    try:
        majority_vote_by_work(excerpts, [])
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_build_confusion_matrix_counts_true_vs_predicted():
    excerpts = [
        Excerpt(tokens=[], label=0, author="Author A", book_id=1),
        Excerpt(tokens=[], label=0, author="Author A", book_id=1),
        Excerpt(tokens=[], label=0, author="Author A", book_id=1),
        Excerpt(tokens=[], label=1, author="Author B", book_id=2),
    ]
    preds = ["Author A", "Author A", "Author B", "Author B"]
    matrix = build_confusion_matrix(excerpts, preds)

    assert matrix["label_names"] == ["Author A", "Author B"]
    assert matrix["counts"]["Author A"]["Author A"] == 2
    assert matrix["counts"]["Author A"]["Author B"] == 1
    assert matrix["counts"]["Author B"]["Author B"] == 1
    assert matrix["counts"]["Author B"]["Author A"] == 0


def test_build_confusion_matrix_raises_on_length_mismatch():
    excerpts = [Excerpt(tokens=[], label=0, author="Author A", book_id=1)]
    try:
        build_confusion_matrix(excerpts, [])
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_render_confusion_matrix_includes_short_labels_and_counts():
    excerpts = [
        Excerpt(tokens=[], label=0, author="Jane Austen", book_id=1),
        Excerpt(tokens=[], label=0, author="Jane Austen", book_id=1),
        Excerpt(tokens=[], label=1, author="Charles Dickens", book_id=2),
    ]
    # Jane Austen: one excerpt correctly predicted, one predicted as Dickens.
    # Charles Dickens: correctly predicted every time.
    preds = ["Jane Austen", "Charles Dickens", "Charles Dickens"]
    matrix = build_confusion_matrix(excerpts, preds)
    report = render_confusion_matrix(matrix, title="Test model")

    assert "Test model" in report
    # label_names sorted alphabetically -> Charles Dickens, Jane Austen
    assert "| Dickens | **1** |  |" in report
    assert "| Austen | 1 | **1** |" in report


def _write_processed(processed_dir, slug, book_id, word_count):
    path = processed_dir / slug / f"{book_id}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(" ".join([f"{slug}word"] * word_count), encoding="utf-8")


def _authors_cfg():
    return {
        "min_train_words": 1,
        "authors": [
            {
                "name": "Author A",
                "slug": "authora",
                "works": [
                    {"book_id": 1, "title": "Train1"},
                    {"book_id": 2, "title": "Dev"},
                    {"book_id": 3, "title": "Test"},
                ],
                "dev_work": 2,
                "test_work": 3,
            },
            {
                "name": "Author B",
                "slug": "authorb",
                "works": [
                    {"book_id": 1, "title": "Train1"},
                    {"book_id": 2, "title": "Dev"},
                    {"book_id": 3, "title": "Test"},
                ],
                "dev_work": 2,
                "test_work": 3,
            },
        ],
    }


def _write_corpus(tmp_path):
    processed_dir = tmp_path / "processed"
    for slug in ("authora", "authorb"):
        _write_processed(processed_dir, slug, 1, 200)
        _write_processed(processed_dir, slug, 2, 200)
        _write_processed(processed_dir, slug, 3, 200)

    authors_cfg_path = tmp_path / "authors.yaml"
    authors_cfg_path.write_text(yaml.dump(_authors_cfg()))
    return processed_dir, authors_cfg_path


def test_baseline_dev_predictions_end_to_end(tmp_path):
    processed_dir, authors_cfg_path = _write_corpus(tmp_path)

    training_cfg_path = tmp_path / "training.yaml"
    training_cfg_path.write_text(
        yaml.dump(
            {
                "seed": 1,
                "data": {
                    "authors_config": str(authors_cfg_path),
                    "processed_dir": str(processed_dir),
                    "chunk_size_tokens": 5,
                    "max_vocab_size": 200,
                    "val_fraction": 0.2,
                },
                "model": {"d_model": 16, "nhead": 2, "num_layers": 1, "dim_feedforward": 32, "dropout": 0.0, "max_seq_len": 10},
                "train": {"batch_size": 4, "epochs": 1, "learning_rate": 0.001, "weight_decay": 0.0, "snapshot_every_n_epochs": 1, "snapshots_dir": str(tmp_path / "snapshots")},
            }
        )
    )

    run_dir = run_baseline_training(training_cfg_path, run_id="testbaseline", top_n_function_words=5, output_dir=tmp_path / "baseline_runs")

    dev_excerpts, predicted_names = baseline_dev_predictions(run_dir, training_cfg_path)
    assert len(dev_excerpts) == len(predicted_names)

    result = majority_vote_by_work(dev_excerpts, predicted_names)
    assert result["n_works"] == 2  # one dev work per author


def test_neural_dev_predictions_end_to_end(tmp_path):
    processed_dir, authors_cfg_path = _write_corpus(tmp_path)

    training_cfg_path = tmp_path / "training.yaml"
    training_cfg_path.write_text(
        yaml.dump(
            {
                "seed": 1,
                "data": {
                    "authors_config": str(authors_cfg_path),
                    "processed_dir": str(processed_dir),
                    "chunk_size_tokens": 5,
                    "max_vocab_size": 200,
                    "val_fraction": 0.2,
                },
                "model": {"d_model": 16, "nhead": 2, "num_layers": 1, "dim_feedforward": 32, "dropout": 0.0, "max_seq_len": 10},
                "train": {"batch_size": 4, "epochs": 1, "learning_rate": 0.001, "weight_decay": 0.0, "snapshot_every_n_epochs": 1, "snapshots_dir": str(tmp_path / "snapshots")},
            }
        )
    )

    snapshots_dir = run_training(training_cfg_path, run_id="testneural")
    (snapshot_dir,) = snapshots_dir.glob("testneural_epoch001_*")

    dev_excerpts, predicted_names = neural_dev_predictions(snapshot_dir)
    assert len(dev_excerpts) == len(predicted_names)

    result = majority_vote_by_work(dev_excerpts, predicted_names)
    assert result["n_works"] == 2
