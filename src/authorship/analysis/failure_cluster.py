"""Follow-up diagnostics on the confusion-matrix failure cluster
(journal §19.5): is the low-accuracy tail a clean bimodal split or a
skewed tail with a middle band? Is it driven by training-data volume,
or by genuine stylistic/genre overlap independent of any classifier
(checked via Burrows' Delta distance, which has no learned weights to
confound the answer)? Is a given confusion mutual (two-way overlap) or
one-directional (a "sink" class absorbing misclassifications without
the reverse happening)?

All four checks reuse already-computed or already-persisted numbers --
per-author dev/test accuracy already written to disk, and an existing
Delta run's profiles/z-score stats -- no new model training or
evaluation. The macro-average-on-test-accuracy path only re-reads
already-written `final_test_metrics.json` files -- it never re-scores
`test_work`.
"""

from __future__ import annotations

import json
from pathlib import Path


def macro_average_accuracy(per_author_accuracy: dict[str, float | None]) -> float:
    """Unweighted mean of per-author accuracies -- unlike the usual
    micro/aggregate accuracy, which is implicitly weighted by how many
    excerpts each author's held-out book happens to contain."""
    values = [v for v in per_author_accuracy.values() if v is not None]
    return sum(values) / len(values) if values else 0.0


def training_volume_vs_accuracy(
    authors_cfg: dict, processed_dir: Path, per_author_accuracy: dict[str, float]
) -> dict:
    """Pairs each author's training word count (excluding dev_work/
    test_work) with their accuracy and correlates the two -- tests
    whether a low-accuracy author is plausibly just data-starved, or
    whether (like Brontë, with the most dev excerpts of any author)
    their failure can't be explained by a lack of training data."""
    from authorship.analysis.vocab_overlap import pearson_correlation
    from authorship.data.sufficiency import author_train_word_count

    rows = []
    for author in authors_cfg["authors"]:
        name = author["name"]
        acc = per_author_accuracy.get(name)
        if acc is None:
            continue
        rows.append(
            {
                "author": name,
                "training_words": author_train_word_count(author, processed_dir),
                "accuracy": acc,
            }
        )
    r = pearson_correlation([row["training_words"] for row in rows], [row["accuracy"] for row in rows])
    return {"r": r, "n": len(rows), "per_author": rows}


def load_delta_profiles(run_dir: Path) -> tuple[dict[str, list[float]], list[float], list[float]]:
    """Loads the already-persisted profiles/z-score stats from an
    existing Delta run directory (e.g. baseline_runs/delta_fw_v1) --
    the exact profiles that already produced that run's reported test
    accuracy, not a re-derived approximation."""
    run_dir = Path(run_dir)
    profiles = json.loads((run_dir / "profiles.json").read_text())
    stats = json.loads((run_dir / "zscore_stats.json").read_text())
    return profiles, stats["means"], stats["stds"]


def delta_pairwise_distances(
    profiles: dict[str, list[float]],
    means: list[float],
    stds: list[float],
    authors: list[str] | None = None,
) -> dict[str, dict[str, float]]:
    """Full pairwise z-scored Delta distance matrix among the given
    authors (or all profiled authors if not given) -- answers whether
    confusable authors are objectively close in stylistic feature
    space, independent of any classifier's decision boundary. Inlines
    the same z-score + mean-abs-distance logic as
    baseline/delta.py::classify_by_delta rather than importing its
    private _zscore helper."""

    def zscore(vector: list[float]) -> list[float]:
        return [(v - m) / s if s else 0.0 for v, m, s in zip(vector, means, stds)]

    names = authors if authors is not None else list(profiles)
    zscored = {name: zscore(profiles[name]) for name in names}

    distances: dict[str, dict[str, float]] = {name: {} for name in names}
    for a in names:
        for b in names:
            if a == b:
                continue
            distances[a][b] = sum(abs(x - y) for x, y in zip(zscored[a], zscored[b])) / len(zscored[a])
    return distances


def nearest_delta_neighbor(distances: dict[str, dict[str, float]], author: str) -> tuple[str, float]:
    """The minimum-distance other author for `author`, per an
    already-computed delta_pairwise_distances() matrix."""
    row = distances[author]
    return min(row.items(), key=lambda kv: kv[1])


def confusion_asymmetry(matrix: dict) -> list[dict]:
    """For every unordered author pair with any confusion in either
    direction, reports both directions' counts and an asymmetry ratio
    (0.5 = mutual/symmetric, 1.0 = fully one-directional "sink"),
    sorted by total confusion volume descending."""
    label_names = matrix["label_names"]
    counts = matrix["counts"]

    rows = []
    for i, a in enumerate(label_names):
        for b in label_names[i + 1 :]:
            a_to_b = counts[a][b]
            b_to_a = counts[b][a]
            total = a_to_b + b_to_a
            if total == 0:
                continue
            rows.append(
                {
                    "author_a": a,
                    "author_b": b,
                    "a_to_b": a_to_b,
                    "b_to_a": b_to_a,
                    "total": total,
                    "asymmetry_ratio": max(a_to_b, b_to_a) / total,
                }
            )
    rows.sort(key=lambda r: -r["total"])
    return rows


def render_failure_cluster_report(
    macro_micro_rows: list[dict],
    training_volume_results: dict[str, dict],
    delta_neighbor_rows: list[dict],
    delta_pairwise_rows: list[dict],
    asymmetry_rows: list[dict],
    top_n_asymmetry: int = 15,
) -> str:
    lines = [
        "# Failure-cluster diagnostics",
        "",
        "Follow-up on the confusion-matrix critique (journal §19.5-19.6): is the",
        "low-accuracy tail explainable by data volume, genuine Delta-space",
        "stylistic overlap, or one-directional \"sink\" confusion rather than",
        "mutual overlap?",
        "",
        "## 1. Macro- vs. micro-average accuracy",
        "",
        "Macro = unweighted mean of per-author accuracy. Micro = the usual",
        "aggregate (correct / total), implicitly weighted by each author's",
        "held-out excerpt count.",
        "",
        "| Model | Split | Micro accuracy | Macro accuracy |",
        "|---|---|---:|---:|",
    ]
    for row in macro_micro_rows:
        lines.append(
            f"| {row['model']} | {row['split']} | {row['micro']:.2%} | {row['macro']:.2%} |"
        )

    lines += ["", "## 2. Training volume vs. accuracy", ""]
    for label, result in training_volume_results.items():
        r = result["r"]
        r_str = f"{r:.3f}" if r is not None else "n/a"
        lines.append(f"### {label}")
        lines.append("")
        lines.append(f"Pearson r = {r_str} (n={result['n']})")
        lines.append("")
        lines.append("| Author | Training words | Accuracy |")
        lines.append("|---|---:|---:|")
        for row in sorted(result["per_author"], key=lambda r: r["training_words"]):
            lines.append(f"| {row['author']} | {row['training_words']:,} | {row['accuracy']:.2%} |")
        lines.append("")

    lines += ["## 3. Burrows' Delta distance (function words) -- nearest neighbor per failure-cluster author", ""]
    lines.append("| Author | Nearest Delta neighbor | Distance | Matches top confusion-matrix target? |")
    lines.append("|---|---|---:|---|")
    for row in delta_neighbor_rows:
        lines.append(
            f"| {row['author']} | {row['neighbor']} | {row['distance']:.3f} | "
            f"{'yes' if row['matches_confusion'] else 'no'} |"
        )

    lines += ["", "### Pairwise Delta distances among failure-cluster authors", ""]
    lines.append("| Author A | Author B | Distance |")
    lines.append("|---|---|---:|")
    for row in delta_pairwise_rows:
        lines.append(f"| {row['author_a']} | {row['author_b']} | {row['distance']:.3f} |")

    lines += ["", "## 4. Confusion asymmetry -- mutual overlap vs. one-directional \"sink\"", ""]
    lines.append("Ratio near 0.5 = mutual/symmetric confusion. Ratio near 1.0 = one author")
    lines.append("absorbs the other's misclassifications with little reverse traffic.")
    lines.append("")
    lines.append("| Author A | Author B | A→B | B→A | Total | Asymmetry ratio |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for row in asymmetry_rows[:top_n_asymmetry]:
        lines.append(
            f"| {row['author_a']} | {row['author_b']} | {row['a_to_b']} | {row['b_to_a']} | "
            f"{row['total']} | {row['asymmetry_ratio']:.2f} |"
        )
    return "\n".join(lines)
