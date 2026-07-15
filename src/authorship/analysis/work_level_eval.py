"""Aggregated, work-level accuracy: does majority-voting excerpt
predictions within a single held-out work reveal a different (and more
realistic) accuracy than scoring isolated 300-token excerpts one at a
time?

Every model in this project is scored at excerpt level -- one
independent guess per 300-token fragment. Real authorship attribution is
a whole-document judgment. Section 13.3/13.5 of the journal already
flagged this specifically for Burrows' Delta ("it wasn't designed for
300-token fragments, its native granularity is whole-document"), but
never checked whether excerpt-level scoring also understates the neural
model or the logistic-regression baseline, both of which see the same
300-token fragments.

Deliberately dev-only, like `analysis/vocab_overlap.py::dev_shortcut_breakdown`
-- raw per-excerpt predictions were never saved during the one-time
final evaluations, so answering this for `test_work` would mean
re-scoring test data a second time, exactly the repeated peeking
`eval/final_eval.py`'s `AlreadyEvaluatedError` guard exists to prevent
(journal §9.2). `dev_work` is structurally identical (one held-out work
per author) and safe to inspect repeatedly.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from authorship.data.dataset import Excerpt


def majority_vote_by_work(excerpts: list[Excerpt], predicted_author_names: list[str]) -> dict:
    """Group excerpts by (author, book_id) -- exactly one group per author
    for a dev/test bucket, since it contains only the single designated
    work -- and take a majority vote of predicted names within each
    group. Returns both the excerpt-level accuracy (for direct
    comparison, same excerpts/predictions) and the work-level accuracy."""
    if len(excerpts) != len(predicted_author_names):
        raise ValueError("excerpts and predicted_author_names must be the same length")

    groups: dict[tuple[str, int], list[str]] = defaultdict(list)
    for excerpt, pred in zip(excerpts, predicted_author_names):
        groups[(excerpt.author, excerpt.book_id)].append(pred)

    excerpt_correct = sum(
        1 for e, pred in zip(excerpts, predicted_author_names) if pred == e.author
    )
    excerpt_level_accuracy = excerpt_correct / len(excerpts) if excerpts else 0.0

    per_work = []
    work_correct = 0
    for (author, book_id), preds in groups.items():
        majority_prediction = Counter(preds).most_common(1)[0][0]
        correct = majority_prediction == author
        work_correct += int(correct)
        per_work.append(
            {
                "author": author,
                "book_id": book_id,
                "n_excerpts": len(preds),
                "majority_prediction": majority_prediction,
                "correct": correct,
            }
        )

    n_works = len(per_work)
    return {
        "excerpt_level_accuracy": excerpt_level_accuracy,
        "work_level_accuracy": (work_correct / n_works) if n_works else 0.0,
        "n_works": n_works,
        "per_work": per_work,
    }


def neural_dev_predictions(snapshot_dir: Path) -> tuple[list[Excerpt], list[str]]:
    """Rebuild dev excerpts + label_names exactly as
    `analysis/vocab_overlap.py::dev_shortcut_breakdown` does, load the
    frozen snapshot, and return (dev_excerpts, predicted_author_names).

    Reconstructs the training-time config from the snapshot's own
    `hparams.json` rather than an externally-passed config path:
    `configs/training.yaml` is a shared file that gets edited in place
    across phases (e.g. `max_excerpts_per_work` capping was added to it
    after some older snapshots were trained), so re-reading a possibly
    drifted live config for an old snapshot silently rebuilds a
    different vocabulary than the one its frozen embedding weights
    correspond to. `hparams.json` is guaranteed to reflect exactly what
    that snapshot was actually trained with.
    """
    import json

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
    from authorship.train.evaluate import predict_labels
    from authorship.train.snapshot import load_snapshot

    config = json.loads((Path(snapshot_dir) / "hparams.json").read_text())
    authors_cfg = load_authors_config(config["data"]["authors_config"])
    processed_dir = Path(config["data"]["processed_dir"])
    chunk_size = config["data"]["chunk_size_tokens"]

    trainval, dev_excerpts, _test_excerpts_unused, label_names = build_excerpts(
        authors_cfg,
        processed_dir,
        chunk_size,
        max_excerpts_per_work=config["data"].get("max_excerpts_per_work"),
        min_train_words=authors_cfg.get("min_train_words"),
        seed=config["seed"],
    )
    del _test_excerpts_unused  # dev-only diagnostic, see module docstring
    train_excerpts, _val_excerpts = split_train_val(
        trainval, config["data"]["val_fraction"], config["seed"]
    )
    vocab = build_vocab(train_excerpts, config["data"]["max_vocab_size"])

    max_seq_len = config["model"]["max_seq_len"]
    dev_ds = AuthorshipDataset(dev_excerpts, vocab, max_seq_len)
    dev_loader = DataLoader(dev_ds, batch_size=config["train"]["batch_size"])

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

    predictions = predict_labels(model, dev_loader, device)
    predicted_names = [label_names[p] for p in predictions]
    return dev_excerpts, predicted_names


def baseline_dev_predictions(run_dir: Path, training_config_path: Path) -> tuple[list[Excerpt], list[str]]:
    """Rebuild dev excerpts + label_names exactly as
    `baseline/train.py::run_baseline_training` does, load the persisted
    pipeline + function words from an existing baseline run directory,
    and return (dev_excerpts, predicted_author_names).

    Reads `include_heuristic_features` back from the run's own
    `hparams.json` rather than a re-specified argument -- same config-drift
    fix pattern as `baseline/final_eval.py` (journal §19.2/§22.1): the flag
    used at train time must be the one used to rebuild features here.
    """
    import joblib

    from authorship.baseline.features import build_feature_matrix
    from authorship.data.dataset import build_excerpts, load_authors_config
    from authorship.train.loop import load_training_config

    run_dir = Path(run_dir)
    config = load_training_config(training_config_path)
    authors_cfg = load_authors_config(config["data"]["authors_config"])
    processed_dir = Path(config["data"]["processed_dir"])
    chunk_size = config["data"]["chunk_size_tokens"]

    _trainval, dev_excerpts, _test_excerpts_unused, label_names = build_excerpts(
        authors_cfg,
        processed_dir,
        chunk_size,
        max_excerpts_per_work=config["data"].get("max_excerpts_per_work"),
        min_train_words=authors_cfg.get("min_train_words"),
        seed=config["seed"],
    )
    del _test_excerpts_unused  # dev-only diagnostic, see module docstring

    pipeline = joblib.load(run_dir / "model.joblib")
    function_words = json.loads((run_dir / "function_words.json").read_text())
    run_hparams = json.loads((run_dir / "hparams.json").read_text())
    include_heuristic = run_hparams.get("include_heuristic_features", False)

    X, _y = build_feature_matrix(dev_excerpts, function_words, include_heuristic)
    predictions = pipeline.predict(X)
    predicted_names = [label_names[p] for p in predictions]
    return dev_excerpts, predicted_names


def build_confusion_matrix(excerpts: list[Excerpt], predicted_author_names: list[str]) -> dict:
    """Excerpt-level confusion matrix: for every true author, counts of
    what each of their excerpts was predicted as. Dev-only, like the
    rest of this module -- built directly from predictions
    `neural_dev_predictions`/`baseline_dev_predictions` already produce,
    no new model runs needed."""
    if len(excerpts) != len(predicted_author_names):
        raise ValueError("excerpts and predicted_author_names must be the same length")

    label_names = sorted({e.author for e in excerpts} | set(predicted_author_names))
    counts = {true_name: {pred_name: 0 for pred_name in label_names} for true_name in label_names}
    for excerpt, pred in zip(excerpts, predicted_author_names):
        counts[excerpt.author][pred] += 1

    return {"label_names": label_names, "counts": counts}


def _short_label(name: str) -> str:
    return name.split()[-1]  # last name -- unique across all 15 authors in this project


def render_confusion_matrix(matrix: dict, title: str = "") -> str:
    label_names = matrix["label_names"]
    counts = matrix["counts"]
    short = {name: _short_label(name) for name in label_names}

    lines = [f"## {title}" if title else "## Confusion matrix", ""]
    lines.append("Rows = true author, columns = predicted author. Diagonal (correct) in **bold**.")
    lines.append("")
    header = "| True \\ Pred | " + " | ".join(short[n] for n in label_names) + " |"
    lines.append(header)
    lines.append("|---|" + "---:|" * len(label_names))
    for true_name in label_names:
        row = counts[true_name]
        cells = []
        for pred_name in label_names:
            count = row[pred_name]
            if count == 0:
                cells.append("")
            elif true_name == pred_name:
                cells.append(f"**{count}**")
            else:
                cells.append(str(count))
        lines.append(f"| {short[true_name]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_work_level_report(results: dict[str, dict]) -> str:
    """results maps a model label (e.g. 'Neural Transformer') to a
    majority_vote_by_work() result dict."""
    lines = [
        "# Work-level (majority-vote) aggregated dev accuracy",
        "",
        "Every model in this project is scored at excerpt level (isolated",
        "300-token fragments). This report checks whether majority-voting",
        "predictions across all excerpts from the same held-out dev work",
        "reveals a materially different accuracy -- dev-only, see module",
        "docstring for why this is never computed against test_work.",
        "",
        "| Model | Excerpt-level dev accuracy | Work-level dev accuracy | N works |",
        "|---|---:|---:|---:|",
    ]
    for label, result in results.items():
        lines.append(
            f"| {label} | {result['excerpt_level_accuracy']:.2%} | "
            f"{result['work_level_accuracy']:.2%} | {result['n_works']} |"
        )

    for label, result in results.items():
        lines.append("")
        lines.append(f"## {label} -- per-work detail")
        lines.append("")
        lines.append("| Author | Book ID | N excerpts | Majority prediction | Correct |")
        lines.append("|---|---:|---:|---|---|")
        for row in sorted(result["per_work"], key=lambda r: r["author"]):
            lines.append(
                f"| {row['author']} | {row['book_id']} | {row['n_excerpts']} | "
                f"{row['majority_prediction']} | {'yes' if row['correct'] else 'no'} |"
            )
    return "\n".join(lines)
