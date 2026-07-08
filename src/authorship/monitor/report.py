"""Reads back the training snapshot history and turns it into the kind of
insight that motivated this module: is the model actually generalizing,
which authors is it weakest on, and does that correlate with how much
training text they have.

Deliberately reads *only* what's already on disk (metrics.json per
snapshot, plus the authors config + processed corpus for word counts) --
no coupling to the training loop itself, so this can run against any
historical run, including ones from a different code version.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from authorship.data.sufficiency import author_train_word_count

_SNAPSHOT_NAME_RE = re.compile(r"^(?P<run_id>.+)_epoch(?P<epoch>\d+)_(?P<reason>best|periodic|final)$")


def load_all_snapshots(snapshots_dir: Path) -> list[dict]:
    """Read every snapshot's metrics.json under snapshots_dir.

    Returns a flat list of dicts: {run_id, epoch, reason, dir, **metrics}.
    Directories that don't match the naming convention are skipped.

    Snapshots from before the train/dev/test split fix (docs/project-
    journal.md section 9) recorded "test_accuracy" / "per_author_test_
    accuracy" for what is really dev-set data (it was evaluated
    repeatedly during training). Normalized to dev_accuracy /
    per_author_dev_accuracy here so old and new runs render on the same
    axes -- correctly relabeled, not silently dropped.
    """
    snapshots = []
    for entry in sorted(Path(snapshots_dir).iterdir()):
        if not entry.is_dir():
            continue
        match = _SNAPSHOT_NAME_RE.match(entry.name)
        metrics_path = entry / "metrics.json"
        if not match or not metrics_path.exists():
            continue
        metrics = json.loads(metrics_path.read_text())
        if "dev_accuracy" not in metrics and "test_accuracy" in metrics:
            metrics["dev_accuracy"] = metrics["test_accuracy"]
            metrics["per_author_dev_accuracy"] = metrics.get("per_author_test_accuracy")
        snapshots.append(
            {
                "run_id": match.group("run_id"),
                "epoch": int(match.group("epoch")),
                "reason": match.group("reason"),
                "dir": entry,
                "mtime": metrics_path.stat().st_mtime,
                **metrics,
            }
        )
    return snapshots


def group_by_run(snapshots: list[dict]) -> dict[str, list[dict]]:
    runs: dict[str, list[dict]] = {}
    for snap in snapshots:
        runs.setdefault(snap["run_id"], []).append(snap)
    for run_snapshots in runs.values():
        run_snapshots.sort(key=lambda s: s["epoch"])
    return runs


def detect_overfitting_trend(
    run_snapshots: list[dict], min_gap_widening: float = 0.03, min_epoch_gap: int = 3
) -> dict | None:
    """Flags the Phase-1 finding, formalized: the val-minus-dev accuracy
    gap widening after dev accuracy peaks is a sign the model is
    memorizing training-work content rather than learning transferable
    style -- a real retraining/early-stopping trigger.

    Uses dev_accuracy (repeatedly-evaluated monitoring set), not a true
    test set -- this detector is itself a development-time tool, so
    using dev data for it is correct; it must never be tuned against
    test_work results (see docs/project-journal.md section 9).

    Deliberately tracks the *gap widening*, not val accuracy's absolute
    movement: val is often already high by the time dev peaks (val
    excerpts share source documents with training, so it climbs fast),
    so a small further rise in val can still hide a real divergence --
    the gap is the part that actually signals memorization vs. transfer.

    Returns None if there's not enough dev-evaluated history, or if no
    such divergence is found.
    """
    evaluated = [s for s in run_snapshots if s.get("dev_accuracy") is not None]
    if len(evaluated) < 2:
        return None

    peak = max(evaluated, key=lambda s: s["dev_accuracy"])
    final = evaluated[-1]
    if final["epoch"] - peak["epoch"] < min_epoch_gap:
        return None

    gap_at_peak = peak["val_accuracy"] - peak["dev_accuracy"]
    gap_at_final = final["val_accuracy"] - final["dev_accuracy"]
    gap_widening = gap_at_final - gap_at_peak
    if gap_widening > min_gap_widening:
        return {
            "peak_dev_epoch": peak["epoch"],
            "peak_dev_accuracy": peak["dev_accuracy"],
            "final_epoch": final["epoch"],
            "final_dev_accuracy": final["dev_accuracy"],
            "gap_at_peak": gap_at_peak,
            "gap_at_final": gap_at_final,
            "gap_widening": gap_widening,
        }
    return None


def per_author_volume_vs_accuracy(
    authors_cfg: dict, processed_dir: Path, snapshot: dict
) -> list[dict]:
    """Joins each author's training word count against their dev accuracy
    in the given snapshot -- worst-generalizing authors first."""
    authors_by_name = {a["name"]: a for a in authors_cfg["authors"]}
    per_author_dev = snapshot.get("per_author_dev_accuracy") or {}

    rows = []
    for name, dev_accuracy in per_author_dev.items():
        author = authors_by_name.get(name)
        train_words = author_train_word_count(author, processed_dir) if author else None
        rows.append({"author": name, "train_words": train_words, "dev_accuracy": dev_accuracy})

    rows.sort(key=lambda r: r["dev_accuracy"])
    return rows


def load_final_test_results(final_eval_dir: Path) -> dict[str, dict]:
    """Scan final_eval_dir for one-time final-test reports written by
    `authorship-final-eval`. Returns {subdirectory_name: metrics_dict}."""
    results = {}
    final_eval_dir = Path(final_eval_dir)
    if not final_eval_dir.is_dir():
        return results
    for entry in sorted(final_eval_dir.iterdir()):
        metrics_path = entry / "final_test_metrics.json"
        if entry.is_dir() and metrics_path.exists():
            results[entry.name] = json.loads(metrics_path.read_text())
    return results


def render_markdown_report(
    all_snapshots: list[dict],
    authors_cfg: dict,
    processed_dir: Path,
    final_test_results: dict[str, dict] | None = None,
) -> str:
    runs = group_by_run(all_snapshots)
    final_test_results = final_test_results or {}
    lines = ["# Training Monitoring Report", ""]

    lines.append(
        "Per-epoch numbers below are **dev accuracy** -- a held-out work "
        "evaluated repeatedly during training/development, used to track "
        "progress and diagnose problems. It is NOT a blind test set (see "
        "docs/project-journal.md section 9). The only unbiased numbers in "
        "this report are under \"Final test evaluation\", each produced by "
        "`authorship-final-eval` exactly once against a frozen snapshot."
    )
    lines.append("")

    lines.append("## Runs found")
    lines.append("")
    lines.append("| Run | Snapshots | Epoch range |")
    lines.append("|---|---:|---|")
    for run_id, snaps in sorted(runs.items()):
        lines.append(f"| {run_id} | {len(snaps)} | {snaps[0]['epoch']}-{snaps[-1]['epoch']} |")
    lines.append("")

    if final_test_results:
        lines.append("## Final test evaluation (one-time, blind)")
        lines.append("")
        lines.append("| Eval | Test accuracy |")
        lines.append("|---|---:|")
        for name, result in sorted(final_test_results.items()):
            lines.append(f"| {name} | {result['test_accuracy']:.2%} |")
        lines.append("")

    for run_id, snaps in sorted(runs.items()):
        lines.append(f"## Run: {run_id}")
        lines.append("")
        lines.append("| Epoch | Val acc | Dev acc |")
        lines.append("|---:|---:|---:|")
        for snap in snaps:
            dev_acc = snap.get("dev_accuracy")
            dev_str = f"{dev_acc:.2%}" if dev_acc is not None else "—"
            lines.append(f"| {snap['epoch']} | {snap['val_accuracy']:.2%} | {dev_str} |")
        lines.append("")

        trend = detect_overfitting_trend(snaps)
        if trend:
            lines.append(
                f"**Retraining trigger flagged**: dev accuracy peaked at epoch "
                f"{trend['peak_dev_epoch']} ({trend['peak_dev_accuracy']:.2%}), where the "
                f"val-dev gap was {trend['gap_at_peak']:.2%}. By epoch {trend['final_epoch']} "
                f"(dev {trend['final_dev_accuracy']:.2%}) that gap had widened to "
                f"{trend['gap_at_final']:.2%} (+{trend['gap_widening']:.2%}). This is the "
                f"signature of overfitting to training-work content rather than learning "
                f"transferable author style -- consider early stopping around epoch "
                f"{trend['peak_dev_epoch']}, or more regularization."
            )
        else:
            lines.append(
                "No overfitting divergence detected (either too little dev-evaluated "
                "history, or the val-dev gap didn't meaningfully widen after dev accuracy "
                "peaked)."
            )
        lines.append("")

        final_snapshot = snaps[-1]
        if final_snapshot.get("per_author_dev_accuracy"):
            lines.append("### Per-author dev accuracy vs. training word count")
            lines.append("")
            lines.append("| Author | Train words | Dev acc |")
            lines.append("|---|---:|---:|")
            for row in per_author_volume_vs_accuracy(authors_cfg, processed_dir, final_snapshot):
                words = f"{row['train_words']:,}" if row["train_words"] is not None else "—"
                lines.append(f"| {row['author']} | {words} | {row['dev_accuracy']:.2%} |")
            lines.append("")

    return "\n".join(lines)


def latest_run_id(runs: dict[str, list[dict]]) -> str:
    """The most recently *trained* run, by snapshot file mtime.

    Not the run with the most epochs: runs commonly tie on epoch count
    (everyone uses the same config), so recency has to come from when the
    snapshot was actually written, not from the run_id string or epoch.
    """
    return max(runs, key=lambda r: max(s["mtime"] for s in runs[r]))


def render_charts(all_snapshots: list[dict], output_dir: Path) -> list[Path]:
    """Saves PNG charts to output_dir. Returns the paths written, or an
    empty list if matplotlib isn't installed (`pip install -e ".[monitor]"`)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    runs = group_by_run(all_snapshots)

    fig, ax = plt.subplots(figsize=(8, 5))
    for run_id, snaps in sorted(runs.items()):
        epochs = [s["epoch"] for s in snaps]
        ax.plot(epochs, [s["val_accuracy"] for s in snaps], marker="o", label=f"{run_id} val")
        evaluated = [s for s in snaps if s.get("dev_accuracy") is not None]
        if evaluated:
            ax.plot(
                [s["epoch"] for s in evaluated],
                [s["dev_accuracy"] for s in evaluated],
                marker="s",
                linestyle="--",
                label=f"{run_id} dev",
            )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Validation vs. held-out dev accuracy over training")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    path = output_dir / "val_vs_dev_accuracy.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    written.append(path)

    run_id = latest_run_id(runs)
    final_snapshot = runs[run_id][-1]
    per_author = final_snapshot.get("per_author_dev_accuracy")
    if per_author:
        authors_sorted = sorted(per_author.items(), key=lambda kv: kv[1])
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh([a for a, _ in authors_sorted], [v for _, v in authors_sorted])
        ax.set_xlabel("Held-out dev accuracy")
        ax.set_title(f"Per-author dev accuracy ({run_id}, epoch {final_snapshot['epoch']})")
        ax.grid(alpha=0.3, axis="x")
        path = output_dir / "per_author_dev_accuracy.png"
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        written.append(path)

    return written
