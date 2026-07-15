"""Orchestrates one classical-baseline training run: build the same
splits the neural pipeline uses (same config, same seed, same capping),
select function words from training-only text, fit the model, evaluate
against dev, and persist a self-contained run directory -- deliberately
lighter-weight than a neural snapshot (no epochs to capture), but
carrying the same reproducibility artifacts (hparams, data manifest,
environment, human-readable report).
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib

from authorship.baseline.features import select_function_words
from authorship.baseline.model import train_baseline
from authorship.data.dataset import build_excerpts, load_authors_config
from authorship.data.manifest import load_manifest
from authorship.data.token_stats import global_training_token_counts
from authorship.train.loop import load_training_config
from authorship.train.snapshot import environment_info


def render_baseline_report(run_id: str, hparams: dict, metrics: dict, env: dict) -> str:
    lines = [
        f"# Baseline run: {run_id}",
        "",
        f"- Function words: {hparams['top_n_function_words']}",
        f"- Heuristic features: {hparams.get('include_heuristic_features', False)}",
        f"- Dev accuracy: {metrics['dev_accuracy']:.2%}",
        f"- Dev loss: {metrics['dev_loss']:.4f}" if metrics["dev_loss"] is not None else "- Dev loss: n/a",
        f"- Python: {env.get('python_version', 'unknown')}",
        f"- Git commit: {env.get('git_commit', 'unknown')}",
        "",
        "## Per-author dev accuracy",
    ]
    for author, acc in sorted(
        metrics["per_author_dev_accuracy"].items(), key=lambda kv: (kv[1] is None, kv[1])
    ):
        lines.append(f"- {author}: {'n/a' if acc is None else f'{acc:.2%}'}")
    return "\n".join(lines)


def run_baseline_training(
    training_config_path: Path,
    run_id: str,
    top_n_function_words: int = 150,
    output_dir: Path = Path("baseline_runs"),
    include_heuristic_features: bool = False,
) -> Path:
    config = load_training_config(training_config_path)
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
    del _test_excerpts_unused  # never touch test data during training -- see docs/project-journal.md section 9

    global_counts = global_training_token_counts(authors_cfg, processed_dir)
    function_words = select_function_words(global_counts, top_n=top_n_function_words)

    result = train_baseline(
        trainval, dev_excerpts, function_words, label_names, include_heuristic_features
    )
    print(
        f"train={len(trainval)} dev={len(dev_excerpts)} function_words={len(function_words)} "
        f"heuristic_features={include_heuristic_features} dev_acc={result['dev_accuracy']:.2%}",
        flush=True,
    )

    run_dir = Path(output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(result["pipeline"], run_dir / "model.joblib")
    (run_dir / "function_words.json").write_text(json.dumps(function_words, indent=2))

    metrics = {
        "dev_accuracy": result["dev_accuracy"],
        "dev_loss": result["dev_loss"],
        "per_author_dev_accuracy": result["per_author_dev_accuracy"],
    }
    (run_dir / "dev_metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True))

    hparams = {
        **config,
        "top_n_function_words": top_n_function_words,
        "include_heuristic_features": include_heuristic_features,
        "label_names": label_names,
    }
    (run_dir / "hparams.json").write_text(json.dumps(hparams, indent=2, sort_keys=True, default=str))

    data_manifest_path = processed_dir.parent / "manifest.json"
    data_manifest = load_manifest(data_manifest_path) if data_manifest_path.exists() else {}
    (run_dir / "data_manifest.json").write_text(json.dumps(data_manifest, indent=2, sort_keys=True))

    env = environment_info()
    (run_dir / "environment.json").write_text(json.dumps(env, indent=2, sort_keys=True))
    (run_dir / "REPORT.md").write_text(render_baseline_report(run_id, hparams, metrics, env))

    return run_dir
