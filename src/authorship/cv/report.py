"""Aggregates leave-one-work-out validation-cycling fold results into a
per-author report: which work played dev each fold, whether it was a
genuine rotation or a floor-fallback, and how much dev accuracy varies
across genuinely-rotated folds -- the direct answer to "is this author's
dev accuracy real, or just which book happened to get held out."

Mean/std are computed only over genuinely-rotated folds: a fallback fold
repeats the original assignment, so including it would artificially
shrink the apparent variance rather than measure anything new.
"""

from __future__ import annotations

import statistics


def summarize_cv(fold_results: list[dict]) -> str:
    author_names: set[str] = set()
    for fold in fold_results:
        author_names.update(fold["decisions"].keys())

    lines = ["# Validation cycling summary", "", f"{len(fold_results)} fold(s) run.", ""]
    lines += [
        "| Author | Per-fold: work used = dev acc (rotated/fallback) | Rotated mean ± std |",
        "|---|---|---|",
    ]

    for author in sorted(author_names):
        cells = []
        rotated_accs = []
        for fold in fold_results:
            decision = fold["decisions"].get(author)
            if decision is None:
                continue
            acc = fold["per_author_dev_accuracy"].get(author)
            acc_str = "n/a" if acc is None else f"{acc:.1%}"
            tag = "rotated" if decision["rotated"] else "fallback"
            cells.append(
                f"f{fold['fold_index']}: work {decision['dev_work_used']} = {acc_str} ({tag})"
            )
            if decision["rotated"] and acc is not None:
                rotated_accs.append(acc)

        if len(rotated_accs) >= 2:
            mean = statistics.mean(rotated_accs)
            std = statistics.pstdev(rotated_accs)
            variance_str = f"{mean:.1%} ± {std:.1%} (n={len(rotated_accs)})"
        elif len(rotated_accs) == 1:
            variance_str = f"only 1 rotated fold ({rotated_accs[0]:.1%}) -- can't measure variance"
        else:
            variance_str = "no rotated folds -- insufficient candidate works to measure rotation variance"

        lines.append(f"| {author} | {'; '.join(cells)} | {variance_str} |")

    return "\n".join(lines)
