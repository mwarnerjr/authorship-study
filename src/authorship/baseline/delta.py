"""Burrows' Delta: the canonical distance-based authorship-attribution
method (Federalist Papers, English-prose stylometry), as opposed to a
discriminative classifier like `baseline/model.py`'s logistic regression.

Adapted here to score at the excerpt level (the same unit as every other
number in this project) rather than Delta's traditional whole-document
scoring -- a deliberate, disclosed simplification for comparability, at
the cost of some of Delta's usual robustness (which benefits from
scoring one long document at once).

Feature-agnostic: every function takes a `vectorize_fn: Excerpt -> list[float]`
closure, so the same implementation works for function-word frequencies
or character n-gram frequencies (`baseline/features.py`) without knowing
which one it is.
"""

from __future__ import annotations

from authorship.data.dataset import Excerpt


def build_author_profiles(
    trainval_excerpts: list[Excerpt], vectorize_fn
) -> dict[str, list[float]]:
    """Per author, the mean feature vector across their training excerpts."""
    sums: dict[str, list[float]] = {}
    counts: dict[str, int] = {}
    for excerpt in trainval_excerpts:
        vector = vectorize_fn(excerpt)
        if excerpt.author not in sums:
            sums[excerpt.author] = [0.0] * len(vector)
            counts[excerpt.author] = 0
        for i, value in enumerate(vector):
            sums[excerpt.author][i] += value
        counts[excerpt.author] += 1
    return {author: [total / counts[author] for total in totals] for author, totals in sums.items()}


def delta_zscore_stats(profiles: dict[str, list[float]]) -> tuple[list[float], list[float]]:
    """Mean/std of each feature computed ACROSS the author profile vectors
    (not across individual excerpts) -- the specific, easy-to-get-wrong
    part of Delta: z-scoring is relative to the distribution of author
    means."""
    authors = list(profiles)
    n_features = len(profiles[authors[0]])
    means: list[float] = []
    stds: list[float] = []
    for i in range(n_features):
        values = [profiles[a][i] for a in authors]
        mean = sum(values) / len(values)
        variance = sum((v - mean) ** 2 for v in values) / len(values)
        means.append(mean)
        stds.append(variance**0.5)
    return means, stds


def _zscore(vector: list[float], means: list[float], stds: list[float]) -> list[float]:
    return [(v - mean) / std if std else 0.0 for v, mean, std in zip(vector, means, stds)]


def classify_by_delta(
    vector: list[float],
    profiles: dict[str, list[float]],
    means: list[float],
    stds: list[float],
    label_names: list[str],
) -> int:
    """Predicted label index: the author profile with the smallest mean
    absolute z-scored ("Delta") distance to the given vector."""
    z_vector = _zscore(vector, means, stds)
    best_author = None
    best_distance = None
    for author, profile in profiles.items():
        z_profile = _zscore(profile, means, stds)
        distance = sum(abs(a - b) for a, b in zip(z_vector, z_profile)) / len(z_vector)
        if best_distance is None or distance < best_distance:
            best_distance = distance
            best_author = author
    return label_names.index(best_author)


def evaluate_delta(
    trainval_excerpts: list[Excerpt],
    eval_excerpts: list[Excerpt],
    vectorize_fn,
    label_names: list[str],
) -> dict:
    """Builds author profiles from trainval, classifies each eval excerpt
    by Delta distance. Same return shape as
    `baseline/model.py::evaluate_baseline` for direct comparability."""
    profiles = build_author_profiles(trainval_excerpts, vectorize_fn)
    means, stds = delta_zscore_stats(profiles)

    if not eval_excerpts:
        return {"accuracy": 0.0, "per_author_accuracy": {name: None for name in label_names}}

    per_author_correct = {name: 0 for name in label_names}
    per_author_total = {name: 0 for name in label_names}
    correct = 0
    for excerpt in eval_excerpts:
        vector = vectorize_fn(excerpt)
        predicted_label = classify_by_delta(vector, profiles, means, stds, label_names)
        per_author_total[excerpt.author] += 1
        if label_names[predicted_label] == excerpt.author:
            per_author_correct[excerpt.author] += 1
            correct += 1

    per_author_accuracy = {
        name: (per_author_correct[name] / per_author_total[name]) if per_author_total[name] else None
        for name in label_names
    }
    return {"accuracy": correct / len(eval_excerpts), "per_author_accuracy": per_author_accuracy}
