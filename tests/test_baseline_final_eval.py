import yaml

from authorship.baseline.final_eval import run_baseline_final_evaluation
from authorship.baseline.train import run_baseline_training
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


def test_baseline_final_eval_runs_once_and_refuses_to_rerun_without_force(tmp_path):
    training_cfg_path = _make_project(tmp_path)
    run_dir = run_baseline_training(
        training_cfg_path, run_id="testrun", top_n_function_words=5, output_dir=tmp_path / "baseline_runs"
    )
    output_dir = tmp_path / "final_evaluation" / "testrun"

    result = run_baseline_final_evaluation(training_cfg_path, run_dir, output_dir)
    assert 0.0 <= result["test_accuracy"] <= 1.0
    assert set(result["per_author_test_accuracy"]) == {"Author A", "Author B"}
    assert (output_dir / "FINAL_TEST_REPORT.md").exists()
    assert (output_dir / "final_test_metrics.json").exists()

    try:
        run_baseline_final_evaluation(training_cfg_path, run_dir, output_dir)
        assert False, "expected AlreadyEvaluatedError"
    except AlreadyEvaluatedError:
        pass

    result2 = run_baseline_final_evaluation(training_cfg_path, run_dir, output_dir, force=True)
    assert result2["test_accuracy"] == result["test_accuracy"]


def test_baseline_final_eval_reads_heuristic_flag_from_hparams(tmp_path):
    # No --include-heuristic-features-style argument is passed to final-eval
    # at all -- it must pick the flag up from the run's own hparams.json,
    # written at train time, so train/eval can never drift apart.
    training_cfg_path = _make_project(tmp_path)
    run_dir = run_baseline_training(
        training_cfg_path,
        run_id="testrun_heuristic",
        top_n_function_words=5,
        output_dir=tmp_path / "baseline_runs",
        include_heuristic_features=True,
    )
    output_dir = tmp_path / "final_evaluation" / "testrun_heuristic"

    result = run_baseline_final_evaluation(training_cfg_path, run_dir, output_dir)
    assert 0.0 <= result["test_accuracy"] <= 1.0
