"""One-time, blind held-out test evaluation.

This is the ONLY code path in the project allowed to touch `test_work`
data (see configs/authors.yaml and docs/project-journal.md section 9 for
why that separation exists). It is meant to run exactly once per frozen
snapshot: the tool refuses to overwrite an existing report for the same
output path unless `force=True` is passed, because re-running after
seeing a result -- and being tempted to react to it -- is exactly the
kind of repeated peeking that would compromise the test set's validity.

Rebuilds the training-time vocab deterministically from the same config
and seed the frozen snapshot was trained with, so token ids line up with
its embedding table, then loads the snapshot's weights and evaluates
once against test_work.
"""

from __future__ import annotations

import json
from pathlib import Path

from torch.utils.data import DataLoader

from authorship.data.dataset import (
    AuthorshipDataset,
    build_excerpts,
    build_vocab,
    load_authors_config,
    split_train_val,
)
from authorship.model.transformer import AuthorshipTransformer
from authorship.train.device import get_device
from authorship.train.evaluate import evaluate_model
from authorship.train.loop import load_training_config
from authorship.train.snapshot import load_snapshot

REPORT_FILENAME = "FINAL_TEST_REPORT.md"
METRICS_FILENAME = "final_test_metrics.json"


class AlreadyEvaluatedError(RuntimeError):
    """Raised when a final evaluation report already exists at the output path."""


def render_final_report(result: dict) -> str:
    lines = [
        "# FINAL TEST EVALUATION -- one-time, blind",
        "",
        "This number came from evaluating a frozen snapshot against `test_work` "
        "data exactly once. It must not be used to pick a different snapshot, "
        "retune hyperparameters or detector thresholds, or change the author "
        "roster -- doing so in response to this number would compromise its "
        "validity as an unbiased test result.",
        "",
        f"- Snapshot: {result['snapshot_dir']}",
        f"- Test accuracy: {result['test_accuracy']:.2%}",
        "- Test loss: "
        + ("n/a (not applicable for this model type)" if result["test_loss"] is None else f"{result['test_loss']:.4f}"),
        "",
        "## Per-author test accuracy",
    ]
    for author, acc in sorted(result["per_author_test_accuracy"].items(), key=lambda kv: kv[1]):
        lines.append(f"- {author}: {acc:.2%}")
    return "\n".join(lines)


def run_final_evaluation(
    training_config_path: Path,
    snapshot_dir: Path,
    output_dir: Path,
    force: bool = False,
) -> dict:
    report_path = output_dir / REPORT_FILENAME
    if report_path.exists() and not force:
        raise AlreadyEvaluatedError(
            f"{report_path} already exists. A final test evaluation is meant to run "
            "exactly once per frozen snapshot. Pass force=True (--force) only if you "
            "understand this and accept that repeated evaluation compromises the "
            "test set's validity."
        )

    config = load_training_config(training_config_path)
    authors_cfg = load_authors_config(config["data"]["authors_config"])
    processed_dir = Path(config["data"]["processed_dir"])
    chunk_size = config["data"]["chunk_size_tokens"]

    shortcut_vocab = None
    if config["data"].get("delexicalize"):
        from authorship.data.delexicalize import build_shortcut_vocab

        shortcut_vocab = build_shortcut_vocab(
            authors_cfg,
            processed_dir,
            top_k=config["data"].get("delexicalize_top_k", 200),
            min_count=config["data"].get("delexicalize_min_count", 5),
            exclude_top_n_global=config["data"].get("delexicalize_exclude_top_n_global", 150),
        )

    # Reconstruct the exact training-time train/vocab split -- deterministic
    # given the same config + seed -- so token ids match the frozen model.
    trainval, _dev_excerpts, test_excerpts, label_names = build_excerpts(
        authors_cfg,
        processed_dir,
        chunk_size,
        max_excerpts_per_work=config["data"].get("max_excerpts_per_work"),
        min_train_words=authors_cfg.get("min_train_words"),
        seed=config["seed"],
        shortcut_vocab=shortcut_vocab,
    )
    train_excerpts, _val_excerpts = split_train_val(
        trainval, config["data"]["val_fraction"], config["seed"]
    )
    vocab = build_vocab(train_excerpts, config["data"]["max_vocab_size"])

    max_seq_len = config["model"]["max_seq_len"]
    test_ds = AuthorshipDataset(test_excerpts, vocab, max_seq_len)
    test_loader = DataLoader(test_ds, batch_size=config["train"]["batch_size"])

    device = get_device()
    model = AuthorshipTransformer(
        vocab_size=len(vocab),
        num_labels=len(label_names),
        d_model=config["model"]["d_model"],
        nhead=config["model"]["nhead"],
        num_layers=config["model"]["num_layers"],
        dim_feedforward=config["model"]["dim_feedforward"],
        dropout=config["model"]["dropout"],
        max_seq_len=max_seq_len,
    ).to(device)
    load_snapshot(snapshot_dir, model, map_location=str(device))

    metrics = evaluate_model(model, test_loader, device, label_names)

    output_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "snapshot_dir": str(snapshot_dir),
        "test_accuracy": metrics["accuracy"],
        "test_loss": metrics["loss"],
        "per_author_test_accuracy": metrics["per_author_accuracy"],
    }
    (output_dir / METRICS_FILENAME).write_text(json.dumps(result, indent=2, sort_keys=True))
    report_path.write_text(render_final_report(result))
    return result
