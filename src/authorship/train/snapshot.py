"""Capture and load self-contained training snapshots (milestones).

Each snapshot directory holds everything needed to reproduce or audit that
point in training: model weights, hyperparameters, metrics, the exact data
manifest used, environment info, and a human-readable report.
"""

from __future__ import annotations

import json
import platform
import subprocess
from pathlib import Path

import torch


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return None


def environment_info() -> dict:
    return {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "git_commit": _git_commit(),
    }


def _fmt_pct(value: float | None) -> str:
    return f"{value:.2%}" if value is not None else "n/a"


def _fmt_float(value: float | None) -> str:
    return f"{value:.4f}" if value is not None else "n/a"


def render_report(run_id: str, hparams: dict, metrics: dict, env: dict) -> str:
    lines = [f"# Training snapshot: {run_id}", ""]
    lines.append(f"- Epoch: {metrics.get('epoch')}")
    lines.append(f"- Train loss: {_fmt_float(metrics.get('train_loss'))}")
    lines.append(f"- Val loss: {_fmt_float(metrics.get('val_loss'))}")
    lines.append(f"- Val accuracy: {_fmt_pct(metrics.get('val_accuracy'))}")
    if metrics.get("test_accuracy") is not None:
        lines.append(f"- Held-out test accuracy: {_fmt_pct(metrics['test_accuracy'])}")

    lines.append("")
    lines.append("## Per-author validation accuracy")
    for author, acc in sorted((metrics.get("per_author_val_accuracy") or {}).items()):
        lines.append(f"- {author}: {_fmt_pct(acc)}")

    if metrics.get("per_author_test_accuracy"):
        lines.append("")
        lines.append("## Per-author held-out test accuracy")
        for author, acc in sorted(metrics["per_author_test_accuracy"].items()):
            lines.append(f"- {author}: {_fmt_pct(acc)}")

    lines.append("")
    lines.append("## Hyperparameters")
    lines.append("```json")
    lines.append(json.dumps(hparams, indent=2, sort_keys=True, default=str))
    lines.append("```")

    lines.append("")
    lines.append("## Environment")
    lines.append("```json")
    lines.append(json.dumps(env, indent=2, sort_keys=True))
    lines.append("```")

    return "\n".join(lines)


def save_snapshot(
    snapshot_dir: Path,
    model: torch.nn.Module,
    hparams: dict,
    metrics: dict,
    data_manifest: dict,
) -> Path:
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), snapshot_dir / "model.pt")
    (snapshot_dir / "hparams.json").write_text(
        json.dumps(hparams, indent=2, sort_keys=True, default=str)
    )
    (snapshot_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True))
    (snapshot_dir / "data_manifest.json").write_text(
        json.dumps(data_manifest, indent=2, sort_keys=True)
    )
    env = environment_info()
    (snapshot_dir / "environment.json").write_text(json.dumps(env, indent=2, sort_keys=True))
    (snapshot_dir / "REPORT.md").write_text(render_report(snapshot_dir.name, hparams, metrics, env))
    return snapshot_dir


def load_snapshot(
    snapshot_dir: Path, model: torch.nn.Module, map_location: str | None = None
) -> torch.nn.Module:
    state_dict = torch.load(snapshot_dir / "model.pt", map_location=map_location)
    model.load_state_dict(state_dict)
    return model
