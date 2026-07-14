"""One-time, blind held-out test evaluation for a Burrows' Delta run.
Mirrors `baseline/final_eval.py` exactly -- same guard class (imported,
not duplicated), same output schema, so it shows up automatically in
`authorship-monitor`'s comparison table.

Only this module and the other `final_eval*` modules are allowed to
touch `test_work` data -- see docs/project-journal.md section 9.
"""

from __future__ import annotations

import json
from pathlib import Path

from authorship.baseline.delta import evaluate_delta
from authorship.baseline.train_delta import vectorizer_from_features_json
from authorship.data.dataset import build_excerpts, load_authors_config
from authorship.eval.final_eval import AlreadyEvaluatedError, render_final_report
from authorship.train.loop import load_training_config

REPORT_FILENAME = "FINAL_TEST_REPORT.md"
METRICS_FILENAME = "final_test_metrics.json"


def run_delta_final_evaluation(
    training_config_path: Path,
    run_dir: Path,
    output_dir: Path,
    force: bool = False,
) -> dict:
    report_path = Path(output_dir) / REPORT_FILENAME
    if report_path.exists() and not force:
        raise AlreadyEvaluatedError(
            f"{report_path} already exists. A final test evaluation is meant to run "
            "exactly once per frozen run. Pass force=True (--force) only if you "
            "understand this and accept that repeated evaluation compromises the "
            "test set's validity."
        )

    run_dir = Path(run_dir)
    config = load_training_config(training_config_path)
    authors_cfg = load_authors_config(config["data"]["authors_config"])
    processed_dir = Path(config["data"]["processed_dir"])
    chunk_size = config["data"]["chunk_size_tokens"]

    trainval, _dev_excerpts, test_excerpts, label_names = build_excerpts(
        authors_cfg,
        processed_dir,
        chunk_size,
        max_excerpts_per_work=config["data"].get("max_excerpts_per_work"),
        min_train_words=authors_cfg.get("min_train_words"),
        seed=config["seed"],
    )

    features_json = json.loads((run_dir / "features.json").read_text())
    vectorize_fn = vectorizer_from_features_json(features_json)

    metrics = evaluate_delta(trainval, test_excerpts, vectorize_fn, label_names)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "snapshot_dir": str(run_dir),
        "test_accuracy": metrics["accuracy"],
        "test_loss": None,
        "per_author_test_accuracy": metrics["per_author_accuracy"],
    }
    (output_dir / METRICS_FILENAME).write_text(json.dumps(result, indent=2, sort_keys=True))
    report_path.write_text(render_final_report(result))
    return result
