"""Orchestrates leave-one-work-out validation cycling: for each fold,
derive a rotated authors config, train a model against it, and collect
per-author dev accuracy so it becomes a distribution instead of a
single noisy sample. See plan.py for the rotation/floor-fallback logic.

Each fold is a full retrain -- the model is trained jointly across all
15 authors, so rotating one author's dev pick means retraining
everything, not just that author. Folds share the base config's
snapshots_dir, disambiguated by run_id (cv_fold0, cv_fold1, ...), the
same way full_run/full_run_v2/etc. already coexist.

Supports four model types (`model_type`): the neural Transformer
(default, unchanged from Phase 3), the logistic-regression baseline,
and both Delta feature variants -- added in Phase 6 specifically to
check whether the classical models' single-draw test accuracy (journal
section 12/13) is a stable result or, like the neural model's per-author
numbers, largely an artifact of which book got held out (section 11.3).
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from authorship.cv.plan import dump_authors_config, plan_fold
from authorship.data.dataset import load_authors_config
from authorship.train.loop import load_training_config

MODEL_TYPES = ("neural", "baseline", "delta_function_words", "delta_char_ngrams")


def _train_and_read_dev_accuracy(
    model_type: str,
    training_cfg_path: Path,
    run_id: str,
    fold_dir: Path,
    top_n_features: int,
    char_n: int,
    include_heuristic_features: bool = False,
) -> dict:
    if model_type == "neural":
        from authorship.train.loop import run_training  # deferred: heavy torch import

        snapshots_dir = run_training(training_cfg_path, run_id=run_id)
        fold_snapshots = sorted(Path(snapshots_dir).glob(f"{run_id}_epoch*_final"))
        if not fold_snapshots:
            fold_snapshots = sorted(Path(snapshots_dir).glob(f"{run_id}_epoch*"))
        metrics = json.loads((fold_snapshots[-1] / "metrics.json").read_text())
        return metrics.get("per_author_dev_accuracy", {})

    if model_type == "baseline":
        from authorship.baseline.train import run_baseline_training

        run_dir = run_baseline_training(
            training_cfg_path,
            run_id,
            top_n_features,
            fold_dir / "baseline_runs",
            include_heuristic_features,
        )
        metrics = json.loads((run_dir / "dev_metrics.json").read_text())
        return metrics.get("per_author_dev_accuracy", {})

    if model_type in ("delta_function_words", "delta_char_ngrams"):
        from authorship.baseline.train_delta import run_delta_training

        feature_type = "function_words" if model_type == "delta_function_words" else "char_ngrams"
        run_dir = run_delta_training(
            training_cfg_path,
            run_id,
            feature_type,
            top_n_features,
            char_n,
            fold_dir / "baseline_runs",
        )
        metrics = json.loads((run_dir / "dev_metrics.json").read_text())
        return metrics.get("per_author_dev_accuracy", {})

    raise ValueError(f"unknown model_type {model_type!r}, expected one of {MODEL_TYPES}")


def run_cross_validation(
    base_training_config_path: Path,
    folds: int,
    work_dir: Path,
    model_type: str = "neural",
    top_n_features: int = 150,
    char_n: int = 4,
    include_heuristic_features: bool = False,
) -> list[dict]:
    base_config = load_training_config(base_training_config_path)
    authors_cfg = load_authors_config(base_config["data"]["authors_config"])
    processed_dir = Path(base_config["data"]["processed_dir"])
    min_train_words = authors_cfg.get("min_train_words", 0)

    work_dir = Path(work_dir)
    fold_results = []

    for fold_index in range(folds):
        fold_dir = work_dir / f"fold{fold_index}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        derived_authors_cfg, decisions = plan_fold(
            authors_cfg, processed_dir, fold_index, min_train_words
        )
        authors_cfg_path = fold_dir / "authors.yaml"
        dump_authors_config(derived_authors_cfg, authors_cfg_path)

        derived_training_cfg = {
            **base_config,
            "data": {**base_config["data"], "authors_config": str(authors_cfg_path)},
        }
        training_cfg_path = fold_dir / "training.yaml"
        training_cfg_path.write_text(yaml.dump(derived_training_cfg))

        run_id = f"cv_fold{fold_index}"
        print(f"[cv] fold {fold_index}: {model_type} run_id={run_id}", flush=True)
        for author_name, decision in decisions.items():
            tag = "rotated" if decision["rotated"] else "FALLBACK"
            print(f"  {author_name}: dev_work={decision['dev_work_used']} ({tag})", flush=True)

        per_author_dev_accuracy = _train_and_read_dev_accuracy(
            model_type,
            training_cfg_path,
            run_id,
            fold_dir,
            top_n_features,
            char_n,
            include_heuristic_features,
        )

        fold_results.append(
            {
                "fold_index": fold_index,
                "decisions": decisions,
                "per_author_dev_accuracy": per_author_dev_accuracy,
            }
        )

    return fold_results
