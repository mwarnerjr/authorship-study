"""One-time, blind held-out test evaluation for the classical stylometric
baseline. Mirrors `authorship.eval.final_eval` exactly -- same guard
class (imported, not duplicated), same refusal to overwrite an existing
report, same output schema (`final_test_metrics.json` /
`FINAL_TEST_REPORT.md`) so it shows up automatically in
`authorship-monitor`'s comparison table alongside the neural model's
result, with no changes needed to `monitor/report.py`.

Only this module and `authorship.eval.final_eval` are allowed to touch
`test_work` data -- see docs/project-journal.md section 9.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib

from authorship.baseline.model import evaluate_baseline
from authorship.data.dataset import build_excerpts, load_authors_config
from authorship.eval.final_eval import AlreadyEvaluatedError, render_final_report
from authorship.train.loop import load_training_config

REPORT_FILENAME = "FINAL_TEST_REPORT.md"
METRICS_FILENAME = "final_test_metrics.json"


def run_baseline_final_evaluation(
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

    _trainval, _dev_excerpts, test_excerpts, label_names = build_excerpts(
        authors_cfg,
        processed_dir,
        chunk_size,
        max_excerpts_per_work=config["data"].get("max_excerpts_per_work"),
        min_train_words=authors_cfg.get("min_train_words"),
        seed=config["seed"],
    )

    pipeline = joblib.load(run_dir / "model.joblib")
    function_words = json.loads((run_dir / "function_words.json").read_text())
    # Read the heuristic-features flag back from the run's own hparams.json
    # rather than a CLI flag here -- re-specifying it risks train/eval drift,
    # the same class of bug fixed in work_level_eval.py (journal section 19.2).
    run_hparams = json.loads((run_dir / "hparams.json").read_text())
    include_heuristic = run_hparams.get("include_heuristic_features", False)

    metrics = evaluate_baseline(pipeline, test_excerpts, function_words, label_names, include_heuristic)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "snapshot_dir": str(run_dir),
        "test_accuracy": metrics["accuracy"],
        "test_loss": metrics["loss"],
        "per_author_test_accuracy": metrics["per_author_accuracy"],
    }
    (output_dir / METRICS_FILENAME).write_text(json.dumps(result, indent=2, sort_keys=True))
    report_path.write_text(render_final_report(result))
    return result
