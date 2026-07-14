import yaml

from authorship.baseline.final_eval_delta import run_delta_final_evaluation
from authorship.baseline.train_delta import run_delta_training
from authorship.eval.final_eval import AlreadyEvaluatedError


def _make_project(tmp_path):
    processed_dir = tmp_path / "processed"
    authors = [
        {
            "name": "Author A",
            "slug": "authora",
            "works": [
                {"book_id": 1, "title": "Train"},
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
                {"book_id": 1, "title": "Train"},
                {"book_id": 2, "title": "Dev"},
                {"book_id": 3, "title": "Test"},
            ],
            "dev_work": 2,
            "test_work": 3,
        },
    ]
    for author in authors:
        for work in author["works"]:
            path = processed_dir / author["slug"] / f"{work['book_id']}.txt"
            path.parent.mkdir(parents=True, exist_ok=True)
            word = f"{author['slug']}word"
            path.write_text(" ".join([word, "the", "and"] * 40), encoding="utf-8")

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


def test_delta_final_eval_runs_once_and_refuses_to_rerun_without_force(tmp_path):
    training_cfg_path = _make_project(tmp_path)
    run_dir = run_delta_training(
        training_cfg_path,
        run_id="testrun",
        feature_type="function_words",
        top_n_features=5,
        output_dir=tmp_path / "baseline_runs",
    )
    output_dir = tmp_path / "final_evaluation" / "testrun"

    result = run_delta_final_evaluation(training_cfg_path, run_dir, output_dir)
    assert 0.0 <= result["test_accuracy"] <= 1.0
    assert set(result["per_author_test_accuracy"]) == {"Author A", "Author B"}
    assert (output_dir / "FINAL_TEST_REPORT.md").exists()
    assert (output_dir / "final_test_metrics.json").exists()
    assert "n/a" in (output_dir / "FINAL_TEST_REPORT.md").read_text()

    try:
        run_delta_final_evaluation(training_cfg_path, run_dir, output_dir)
        assert False, "expected AlreadyEvaluatedError"
    except AlreadyEvaluatedError:
        pass

    result2 = run_delta_final_evaluation(training_cfg_path, run_dir, output_dir, force=True)
    assert result2["test_accuracy"] == result["test_accuracy"]


def test_delta_final_eval_works_for_char_ngrams_feature_type(tmp_path):
    training_cfg_path = _make_project(tmp_path)
    run_dir = run_delta_training(
        training_cfg_path,
        run_id="testrun_char",
        feature_type="char_ngrams",
        top_n_features=10,
        char_n=3,
        output_dir=tmp_path / "baseline_runs",
    )
    output_dir = tmp_path / "final_evaluation" / "testrun_char"

    result = run_delta_final_evaluation(training_cfg_path, run_dir, output_dir)
    assert 0.0 <= result["test_accuracy"] <= 1.0
