"""Shortcut-learning diagnostic: how much of an author's distinctive
training-time vocabulary reappears in their held-out dev/test work, and
whether the model's per-excerpt correctness tracks presence of that
vocabulary rather than transferable style.

Motivated by a real question raised about the val/dev/test findings:
Doyle and Lovecraft (shared-universe writers whose character/place names
recur across works) score comparatively well on held-out books, while
Bronte (whose novels share no such recurring entities) scores worst in
every run despite having the third-most training data. This module makes
that hypothesis checkable with real numbers instead of speculation.

Two stages:
  - Data-only (`author_distinctive_vocab` + `vocab_overlap_report` +
    `correlate_overlap_with_accuracy`): no model needed, safe to run
    against dev_work and test_work alike since it never trains or
    re-evaluates anything -- it's just reading already-processed text.
  - Model-informed (`dev_shortcut_breakdown`): runs a frozen snapshot
    against dev excerpts only. Deliberately dev-only -- test_work stays
    touched exactly once, by authorship.eval.final_eval, per
    docs/project-journal.md section 9.
"""

from __future__ import annotations

from pathlib import Path

from authorship.data.dataset import tokenize
from authorship.data.token_stats import training_tokens_by_author


def _processed_path(processed_dir: Path, slug: str, book_id: int) -> Path:
    return Path(processed_dir) / slug / f"{book_id}.txt"


def author_distinctive_vocab(
    authors_cfg: dict,
    processed_dir: Path,
    top_k: int = 50,
    min_count: int = 5,
    exclude_top_n_global: int = 150,
) -> dict[str, list[str]]:
    """Per author, the top_k training-only tokens most disproportionately
    frequent in that author's training text vs. every other author's,
    excluding the exclude_top_n_global most globally frequent tokens (a
    cheap, dependency-free stand-in for a stopword list -- avoids adding
    an NLP library just for this)."""
    per_author_counts: dict[str, dict[str, int]] = {}
    global_counts: dict[str, int] = {}
    for name, tokens in training_tokens_by_author(authors_cfg, processed_dir).items():
        counts: dict[str, int] = {}
        for tok in tokens:
            counts[tok] = counts.get(tok, 0) + 1
            global_counts[tok] = global_counts.get(tok, 0) + 1
        per_author_counts[name] = counts

    global_total = sum(global_counts.values())
    excluded = {
        tok
        for tok, _ in sorted(global_counts.items(), key=lambda kv: (-kv[1], kv[0]))[
            :exclude_top_n_global
        ]
    }

    result: dict[str, list[str]] = {}
    for author in authors_cfg["authors"]:
        name = author["name"]
        counts = per_author_counts[name]
        author_total = sum(counts.values())
        scored = []
        for tok, count in counts.items():
            if count < min_count or tok in excluded:
                continue
            other_count = global_counts[tok] - count
            other_total = global_total - author_total
            author_freq = count / author_total
            other_freq = (other_count + 1) / (other_total + 1)  # +1 smoothing
            scored.append((author_freq / other_freq, tok))
        scored.sort(key=lambda rt: (-rt[0], rt[1]))
        result[name] = [tok for _, tok in scored[:top_k]]
    return result


def vocab_overlap_report(
    authors_cfg: dict, processed_dir: Path, distinctive_vocab: dict[str, list[str]]
) -> list[dict]:
    """Per author: what fraction of their distinctive training vocabulary
    reappears in their held-out dev_work / test_work."""
    rows = []
    for author in authors_cfg["authors"]:
        name = author["name"]
        distinctive = distinctive_vocab.get(name, [])
        dev_text = _processed_path(
            processed_dir, author["slug"], author["dev_work"]
        ).read_text(encoding="utf-8")
        test_text = _processed_path(
            processed_dir, author["slug"], author["test_work"]
        ).read_text(encoding="utf-8")
        dev_tokens = set(tokenize(dev_text))
        test_tokens = set(tokenize(test_text))
        n = len(distinctive)
        dev_overlap = sum(1 for tok in distinctive if tok in dev_tokens) / n if n else 0.0
        test_overlap = sum(1 for tok in distinctive if tok in test_tokens) / n if n else 0.0
        rows.append(
            {
                "author": name,
                "n_distinctive": n,
                "dev_overlap_frac": dev_overlap,
                "test_overlap_frac": test_overlap,
            }
        )
    return rows


def pearson_correlation(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 2 or n != len(ys):
        return None
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    if var_x == 0 or var_y == 0:
        return None
    return cov / (var_x * var_y) ** 0.5


def correlate_overlap_with_accuracy(
    overlap_rows: list[dict],
    per_author_accuracy: dict[str, float],
    overlap_key: str = "test_overlap_frac",
) -> dict | None:
    """Pearson correlation between an overlap-fraction column and each
    author's (already-computed, elsewhere) accuracy. Returns None if fewer
    than 2 authors have both values available."""
    xs, ys = [], []
    for row in overlap_rows:
        acc = per_author_accuracy.get(row["author"])
        if acc is None:
            continue
        xs.append(row[overlap_key])
        ys.append(acc)
    r = pearson_correlation(xs, ys)
    return None if r is None else {"r": r, "n": len(xs)}


def render_shortcut_report(
    overlap_rows: list[dict],
    test_correlation: dict | None,
    dev_breakdown_rows: list[dict],
) -> str:
    lines = [
        "# Shortcut-learning diagnostic",
        "",
        "Checks whether per-author accuracy tracks *distinctive vocabulary*",
        "(proper nouns, invented words, recurring names) shared between an",
        "author's training works and their held-out work, rather than",
        "transferable style. A high overlap fraction with a high accuracy is",
        "consistent with a lexical shortcut; a high accuracy with LOW overlap",
        "(e.g. an author whose held-out work shares no character names with",
        "training) is evidence of a real stylistic signal instead.",
        "",
        "## Vocabulary overlap: train-distinctive tokens reappearing in held-out work",
        "",
        "| Author | # distinctive tokens | Dev overlap | Test overlap |",
        "|---|---:|---:|---:|",
    ]
    for row in sorted(overlap_rows, key=lambda r: -r["test_overlap_frac"]):
        lines.append(
            f"| {row['author']} | {row['n_distinctive']} | "
            f"{row['dev_overlap_frac']:.0%} | {row['test_overlap_frac']:.0%} |"
        )

    lines.append("")
    if test_correlation is not None:
        lines.append(
            f"Pearson correlation, test-vocabulary-overlap vs. per-author test "
            f"accuracy: r = {test_correlation['r']:.3f} (n={test_correlation['n']})."
        )
    else:
        lines.append("Not enough authors with both an overlap value and a test accuracy to correlate.")

    lines += [
        "",
        "## Model-informed check (dev set only): does having a shortcut token in",
        "the excerpt predict correctness, within the same author?",
        "",
        "| Author | N with token | Acc with token | N without token | Acc without token |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in sorted(dev_breakdown_rows, key=lambda r: r["author"]):
        with_acc = "n/a" if row["accuracy_with_shortcut_token"] is None else f"{row['accuracy_with_shortcut_token']:.0%}"
        without_acc = (
            "n/a" if row["accuracy_without_shortcut_token"] is None else f"{row['accuracy_without_shortcut_token']:.0%}"
        )
        lines.append(
            f"| {row['author']} | {row['n_with_shortcut_token']} | {with_acc} | "
            f"{row['n_without_shortcut_token']} | {without_acc} |"
        )
    return "\n".join(lines)


def dev_shortcut_breakdown(
    authors_cfg: dict,
    processed_dir: Path,
    chunk_size: int,
    distinctive_vocab: dict[str, list[str]],
    training_config_path: Path,
    snapshot_dir: Path,
) -> list[dict]:
    """For a frozen snapshot, split each author's dev excerpts into those
    containing >=1 of that author's distinctive tokens vs. those that
    don't, and compare model accuracy between the two groups. Dev only --
    see module docstring for why test_work is never touched here."""
    from torch.utils.data import DataLoader

    from authorship.data.dataset import (
        AuthorshipDataset,
        build_excerpts,
        build_vocab,
        split_train_val,
    )
    from authorship.model.transformer import AuthorshipTransformer
    from authorship.train.device import get_device
    from authorship.train.evaluate import predict_labels
    from authorship.train.loop import load_training_config
    from authorship.train.snapshot import load_snapshot

    config = load_training_config(training_config_path)
    trainval, dev_excerpts, _test_excerpts_unused, label_names = build_excerpts(
        authors_cfg, processed_dir, chunk_size
    )
    del _test_excerpts_unused  # this diagnostic is dev-only, see module docstring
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

    per_author: dict[str, dict[str, list[int]]] = {}
    for excerpt, pred in zip(dev_excerpts, predictions):
        vocab_set = set(distinctive_vocab.get(excerpt.author, []))
        has_shortcut = any(tok in vocab_set for tok in excerpt.tokens)
        correct = int(label_names[pred] == excerpt.author)
        bucket = per_author.setdefault(excerpt.author, {"with": [0, 0], "without": [0, 0]})
        key = "with" if has_shortcut else "without"
        bucket[key][0] += 1
        bucket[key][1] += correct

    rows = []
    for author_name, buckets in per_author.items():
        n_with, correct_with = buckets["with"]
        n_without, correct_without = buckets["without"]
        rows.append(
            {
                "author": author_name,
                "n_with_shortcut_token": n_with,
                "accuracy_with_shortcut_token": (correct_with / n_with) if n_with else None,
                "n_without_shortcut_token": n_without,
                "accuracy_without_shortcut_token": (
                    correct_without / n_without if n_without else None
                ),
            }
        )
    return rows
