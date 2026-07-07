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
    """Flags the Phase-1 finding, formalized: the val-minus-test accuracy
    gap widening after test accuracy peaks is a sign the model is
    memorizing training-work content rather than learning transferable
    style -- a real retraining/early-stopping trigger.

    Deliberately tracks the *gap widening*, not val accuracy's absolute
    movement: val is often already high by the time test peaks (val
    excerpts share source documents with training, so it climbs fast),
    so a small further rise in val can still hide a real divergence --
    the gap is the part that actually signals memorization vs. transfer.

    Returns None if there's not enough test-evaluated history, or if no
    such divergence is found.
    """
    tested = [s for s in run_snapshots if s.get("test_accuracy") is not None]
    if len(tested) < 2:
        return None

    peak = max(tested, key=lambda s: s["test_accuracy"])
    final = tested[-1]
    if final["epoch"] - peak["epoch"] < min_epoch_gap:
        return None

    gap_at_peak = peak["val_accuracy"] - peak["test_accuracy"]
    gap_at_final = final["val_accuracy"] - final["test_accuracy"]
    gap_widening = gap_at_final - gap_at_peak
    if gap_widening > min_gap_widening:
        return {
            "peak_test_epoch": peak["epoch"],
            "peak_test_accuracy": peak["test_accuracy"],
            "final_epoch": final["epoch"],
            "final_test_accuracy": final["test_accuracy"],
            "gap_at_peak": gap_at_peak,
            "gap_at_final": gap_at_final,
            "gap_widening": gap_widening,
        }
    return None


def per_author_volume_vs_accuracy(
    authors_cfg: dict, processed_dir: Path, snapshot: dict
) -> list[dict]:
    """Joins each author's training word count against their test accuracy
    in the given snapshot -- worst-generalizing authors first."""
    authors_by_name = {a["name"]: a for a in authors_cfg["authors"]}
    per_author_test = snapshot.get("per_author_test_accuracy") or {}

    rows = []
    for name, test_accuracy in per_author_test.items():
        author = authors_by_name.get(name)
        train_words = author_train_word_count(author, processed_dir) if author else None
        rows.append({"author": name, "train_words": train_words, "test_accuracy": test_accuracy})

    rows.sort(key=lambda r: r["test_accuracy"])
    return rows


def render_markdown_report(
    all_snapshots: list[dict], authors_cfg: dict, processed_dir: Path
) -> str:
    runs = group_by_run(all_snapshots)
    lines = ["# Training Monitoring Report", ""]

    lines.append("## Runs found")
    lines.append("")
    lines.append("| Run | Snapshots | Epoch range |")
    lines.append("|---|---:|---|")
    for run_id, snaps in sorted(runs.items()):
        lines.append(f"| {run_id} | {len(snaps)} | {snaps[0]['epoch']}-{snaps[-1]['epoch']} |")
    lines.append("")

    for run_id, snaps in sorted(runs.items()):
        lines.append(f"## Run: {run_id}")
        lines.append("")
        lines.append("| Epoch | Val acc | Test acc |")
        lines.append("|---:|---:|---:|")
        for snap in snaps:
            test_acc = snap.get("test_accuracy")
            test_str = f"{test_acc:.2%}" if test_acc is not None else "—"
            lines.append(f"| {snap['epoch']} | {snap['val_accuracy']:.2%} | {test_str} |")
        lines.append("")

        trend = detect_overfitting_trend(snaps)
        if trend:
            lines.append(
                f"**Retraining trigger flagged**: test accuracy peaked at epoch "
                f"{trend['peak_test_epoch']} ({trend['peak_test_accuracy']:.2%}), where the "
                f"val-test gap was {trend['gap_at_peak']:.2%}. By epoch {trend['final_epoch']} "
                f"(test {trend['final_test_accuracy']:.2%}) that gap had widened to "
                f"{trend['gap_at_final']:.2%} (+{trend['gap_widening']:.2%}). This is the "
                f"signature of overfitting to training-work content rather than learning "
                f"transferable author style -- consider early stopping around epoch "
                f"{trend['peak_test_epoch']}, or more regularization."
            )
        else:
            lines.append(
                "No overfitting divergence detected (either too little test-evaluated "
                "history, or the val-test gap didn't meaningfully widen after test accuracy "
                "peaked)."
            )
        lines.append("")

        final_snapshot = snaps[-1]
        if final_snapshot.get("per_author_test_accuracy"):
            lines.append("### Per-author test accuracy vs. training word count")
            lines.append("")
            lines.append("| Author | Train words | Test acc |")
            lines.append("|---|---:|---:|")
            for row in per_author_volume_vs_accuracy(authors_cfg, processed_dir, final_snapshot):
                words = f"{row['train_words']:,}" if row["train_words"] is not None else "—"
                lines.append(f"| {row['author']} | {words} | {row['test_accuracy']:.2%} |")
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
        tested = [s for s in snaps if s.get("test_accuracy") is not None]
        if tested:
            ax.plot(
                [s["epoch"] for s in tested],
                [s["test_accuracy"] for s in tested],
                marker="s",
                linestyle="--",
                label=f"{run_id} test",
            )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Validation vs. held-out test accuracy over training")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    path = output_dir / "val_vs_test_accuracy.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    written.append(path)

    run_id = latest_run_id(runs)
    final_snapshot = runs[run_id][-1]
    per_author = final_snapshot.get("per_author_test_accuracy")
    if per_author:
        authors_sorted = sorted(per_author.items(), key=lambda kv: kv[1])
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh([a for a, _ in authors_sorted], [v for _, v in authors_sorted])
        ax.set_xlabel("Held-out test accuracy")
        ax.set_title(f"Per-author test accuracy ({run_id}, epoch {final_snapshot['epoch']})")
        ax.grid(alpha=0.3, axis="x")
        path = output_dir / "per_author_test_accuracy.png"
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        written.append(path)

    return written
