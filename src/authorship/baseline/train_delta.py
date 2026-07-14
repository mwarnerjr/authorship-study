"""Orchestrates one Burrows' Delta training run, for either feature type
(function-word frequencies or character n-grams). Reuses the same splits
(same config, seed, capping) as every other model in this project, so
all comparisons are on identical data.

Unlike the logistic-regression baseline, there's no fitted classifier
object -- just author-mean profile vectors and corpus-wide z-score
stats, all plain JSON, no `joblib` needed.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path

from authorship.baseline.delta import build_author_profiles, delta_zscore_stats, evaluate_delta
from authorship.baseline.features import (
    excerpt_char_ngram_vector,
    excerpt_feature_vector,
    select_char_ngrams,
    select_function_words,
)
from authorship.data.dataset import build_excerpts, load_authors_config
from authorship.data.manifest import load_manifest
from authorship.data.token_stats import (
    global_training_char_ngram_counts,
    global_training_token_counts,
)
from authorship.train.loop import load_training_config
from authorship.train.snapshot import environment_info

FEATURE_TYPES = ("function_words", "char_ngrams")


def _select_features_and_vectorizer(feature_type, authors_cfg, processed_dir, top_n, char_n):
    if feature_type == "function_words":
        counts = global_training_token_counts(authors_cfg, processed_dir)
        features = select_function_words(counts, top_n=top_n)
        vectorize_fn = functools.partial(excerpt_feature_vector, function_words=features)
        return features, vectorize_fn
    if feature_type == "char_ngrams":
        counts = global_training_char_ngram_counts(authors_cfg, processed_dir, char_n)
        features = select_char_ngrams(counts, top_n=top_n)
        vectorize_fn = functools.partial(excerpt_char_ngram_vector, ngrams=features, n=char_n)
        return features, vectorize_fn
    raise ValueError(f"unknown feature_type {feature_type!r}, expected one of {FEATURE_TYPES}")


def render_delta_report(run_id: str, hparams: dict, metrics: dict, env: dict) -> str:
    lines = [
        f"# Delta run: {run_id}",
        "",
        f"- Feature type: {hparams['feature_type']}",
        f"- Features: {hparams['top_n_features']}"
        + (f" ({hparams['char_n']}-grams)" if hparams["feature_type"] == "char_ngrams" else ""),
        f"- Dev accuracy: {metrics['dev_accuracy']:.2%}",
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


def run_delta_training(
    training_config_path: Path,
    run_id: str,
    feature_type: str,
    top_n_features: int = 150,
    char_n: int = 4,
    output_dir: Path = Path("baseline_runs"),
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

    features, vectorize_fn = _select_features_and_vectorizer(
        feature_type, authors_cfg, processed_dir, top_n_features, char_n
    )

    dev_metrics = evaluate_delta(trainval, dev_excerpts, vectorize_fn, label_names)
    print(
        f"train={len(trainval)} dev={len(dev_excerpts)} features={len(features)} "
        f"feature_type={feature_type} dev_acc={dev_metrics['accuracy']:.2%}",
        flush=True,
    )

    profiles = build_author_profiles(trainval, vectorize_fn)
    means, stds = delta_zscore_stats(profiles)

    run_dir = Path(output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "profiles.json").write_text(json.dumps(profiles, indent=2, sort_keys=True))
    (run_dir / "zscore_stats.json").write_text(
        json.dumps({"means": means, "stds": stds}, indent=2)
    )
    (run_dir / "features.json").write_text(
        json.dumps({"feature_type": feature_type, "char_n": char_n, "features": features}, indent=2)
    )

    metrics = {
        "dev_accuracy": dev_metrics["accuracy"],
        "per_author_dev_accuracy": dev_metrics["per_author_accuracy"],
    }
    (run_dir / "dev_metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True))

    hparams = {
        **config,
        "feature_type": feature_type,
        "top_n_features": top_n_features,
        "char_n": char_n,
        "label_names": label_names,
    }
    (run_dir / "hparams.json").write_text(json.dumps(hparams, indent=2, sort_keys=True, default=str))

    data_manifest_path = processed_dir.parent / "manifest.json"
    data_manifest = load_manifest(data_manifest_path) if data_manifest_path.exists() else {}
    (run_dir / "data_manifest.json").write_text(json.dumps(data_manifest, indent=2, sort_keys=True))

    env = environment_info()
    (run_dir / "environment.json").write_text(json.dumps(env, indent=2, sort_keys=True))
    (run_dir / "REPORT.md").write_text(render_delta_report(run_id, hparams, metrics, env))

    return run_dir


# Re-exported so final_eval_delta.py can reconstruct the same vectorizer
# from a persisted features.json without duplicating the feature-type
# dispatch logic.
def vectorizer_from_features_json(features_json: dict):
    feature_type = features_json["feature_type"]
    features = features_json["features"]
    if feature_type == "function_words":
        return functools.partial(excerpt_feature_vector, function_words=features)
    if feature_type == "char_ngrams":
        return functools.partial(
            excerpt_char_ngram_vector, ngrams=features, n=features_json["char_n"]
        )
    raise ValueError(f"unknown feature_type {feature_type!r}, expected one of {FEATURE_TYPES}")
