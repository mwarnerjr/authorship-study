"""Command-line entry points: authorship-ingest, authorship-train."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from authorship.data.dataset import load_authors_config
from authorship.data.manifest import WorkRecord, build_manifest, sha256_of_file, write_manifest
from authorship.data.sufficiency import check_sufficiency
from authorship.ingest.clean import CleaningError, clean_text
from authorship.ingest.gutenberg_client import DownloadError, download_book


def ingest_main() -> None:
    parser = argparse.ArgumentParser(description="Download and clean the authorship corpus.")
    parser.add_argument("--authors-config", default=Path("configs/authors.yaml"), type=Path)
    parser.add_argument("--raw-dir", default=Path("data/raw"), type=Path)
    parser.add_argument("--processed-dir", default=Path("data/processed"), type=Path)
    parser.add_argument("--manifest-path", default=Path("data/manifest.json"), type=Path)
    parser.add_argument(
        "--only",
        default=None,
        help="comma-separated author slugs to restrict to (for smoke testing)",
    )
    args = parser.parse_args()

    authors_cfg = load_authors_config(args.authors_config)
    only = set(args.only.split(",")) if args.only else None

    records = []
    failures = []

    for author in authors_cfg["authors"]:
        if only and author["slug"] not in only:
            continue
        for work in author["works"]:
            book_id = work["book_id"]
            print(f"[{author['slug']}] fetching book {book_id} ({work['title']})...")
            try:
                raw_path = download_book(book_id, args.raw_dir)
            except DownloadError as exc:
                print(f"  FAILED to download: {exc}", file=sys.stderr)
                failures.append((author["slug"], book_id, str(exc)))
                continue

            raw_text = raw_path.read_text(encoding="utf-8", errors="replace")
            try:
                cleaned = clean_text(raw_text)
            except CleaningError as exc:
                print(f"  FAILED to clean: {exc}", file=sys.stderr)
                failures.append((author["slug"], book_id, str(exc)))
                continue

            processed_path = args.processed_dir / author["slug"] / f"{book_id}.txt"
            processed_path.parent.mkdir(parents=True, exist_ok=True)
            processed_path.write_text(cleaned, encoding="utf-8")

            records.append(
                WorkRecord(
                    author=author["name"],
                    slug=author["slug"],
                    book_id=book_id,
                    title=work["title"],
                    is_dev_work=(book_id == author["dev_work"]),
                    is_test_work=(book_id == author["test_work"]),
                    raw_path=str(raw_path),
                    raw_sha256=sha256_of_file(raw_path),
                    processed_path=str(processed_path),
                    processed_sha256=sha256_of_file(processed_path),
                )
            )
            print(f"  ok: {len(cleaned):,} chars cleaned")

    manifest = build_manifest(records)
    manifest["generated_at"] = datetime.now(timezone.utc).isoformat()
    write_manifest(manifest, args.manifest_path)
    print(f"\nWrote manifest with {len(records)} works to {args.manifest_path}")

    if only is None:
        try:
            problems = check_sufficiency(authors_cfg, args.processed_dir)
        except FileNotFoundError as exc:
            problems = [f"could not check sufficiency, missing processed file: {exc}"]
        if problems:
            print("\nData sufficiency check FAILED:", file=sys.stderr)
            for problem in problems:
                print(f"  {problem}", file=sys.stderr)
            failures.append(("_sufficiency", 0, "; ".join(problems)))
        else:
            print(
                f"\nData sufficiency check passed for all {len(authors_cfg['authors'])} "
                f"authors (min {authors_cfg['min_train_words']:,} training words)."
            )

    if failures:
        print(f"\n{len(failures)} failures:", file=sys.stderr)
        for slug, book_id, msg in failures:
            print(f"  {slug} {book_id}: {msg}", file=sys.stderr)
        sys.exit(1)


def train_main() -> None:
    from authorship.train.loop import load_training_config, run_training  # deferred: heavy torch import

    parser = argparse.ArgumentParser(description="Train the authorship classifier.")
    parser.add_argument("--config", default=Path("configs/training.yaml"), type=Path)
    parser.add_argument("--run-id", default=None, help="defaults to a UTC timestamp")
    args = parser.parse_args()

    config = load_training_config(args.config)
    max_excerpts_per_work = config["data"].get("max_excerpts_per_work")
    if max_excerpts_per_work is not None:
        from authorship.data.capping import capped_work_limits, capping_report

        authors_cfg = load_authors_config(config["data"]["authors_config"])
        limits = capped_work_limits(
            authors_cfg,
            Path(config["data"]["processed_dir"]),
            config["data"]["chunk_size_tokens"],
            max_excerpts_per_work,
            authors_cfg.get("min_train_words", 0),
        )
        print(f"Excerpt capping enabled (max {max_excerpts_per_work} per training work):")
        for line in capping_report(limits):
            print(f"  {line}")

    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    snapshots_dir = run_training(args.config, run_id)
    print(f"\nDone. Snapshots in {snapshots_dir}")


def monitor_main() -> None:
    from authorship.monitor.report import (
        load_all_snapshots,
        load_final_test_results,
        render_charts,
        render_markdown_report,
    )

    parser = argparse.ArgumentParser(
        description="Compare training snapshots and report learning-progression insights."
    )
    parser.add_argument("--snapshots-dir", default=Path("snapshots"), type=Path)
    parser.add_argument("--authors-config", default=Path("configs/authors.yaml"), type=Path)
    parser.add_argument("--processed-dir", default=Path("data/processed"), type=Path)
    parser.add_argument("--output-dir", default=Path("reports/latest"), type=Path)
    parser.add_argument("--final-eval-dir", default=Path("final_evaluation"), type=Path)
    args = parser.parse_args()

    authors_cfg = load_authors_config(args.authors_config)
    snapshots = load_all_snapshots(args.snapshots_dir)
    if not snapshots:
        print(f"No snapshots found under {args.snapshots_dir}", file=sys.stderr)
        sys.exit(1)

    final_test_results = load_final_test_results(args.final_eval_dir)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = render_markdown_report(
        snapshots, authors_cfg, args.processed_dir, final_test_results
    )
    report_path = args.output_dir / "index.md"
    report_path.write_text(report)
    print(f"Wrote {report_path}")

    chart_paths = render_charts(snapshots, args.output_dir)
    if chart_paths:
        for path in chart_paths:
            print(f"Wrote {path}")
    else:
        print(
            "matplotlib not installed -- skipped charts. "
            'Install with `pip install -e ".[monitor]"` to enable them.'
        )


def final_eval_main() -> None:
    from authorship.eval.final_eval import AlreadyEvaluatedError, run_final_evaluation

    parser = argparse.ArgumentParser(
        description=(
            "One-time, blind evaluation of a frozen snapshot against test_work data. "
            "Run exactly once per snapshot -- see docs/project-journal.md section 9."
        )
    )
    parser.add_argument("--config", default=Path("configs/training.yaml"), type=Path)
    parser.add_argument("--snapshot-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-run even if a final test report already exists at --output-dir "
        "(compromises the test set's validity -- only for genuine re-runs, e.g. a code fix)",
    )
    args = parser.parse_args()

    try:
        result = run_final_evaluation(args.config, args.snapshot_dir, args.output_dir, args.force)
    except AlreadyEvaluatedError as exc:
        print(f"Refusing to run: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"Final test accuracy: {result['test_accuracy']:.2%}")
    print(f"Wrote {args.output_dir / 'FINAL_TEST_REPORT.md'}")


def diagnose_shortcuts_main() -> None:
    from authorship.analysis.vocab_overlap import (
        author_distinctive_vocab,
        correlate_overlap_with_accuracy,
        dev_shortcut_breakdown,
        render_shortcut_report,
        vocab_overlap_report,
    )
    from authorship.monitor.report import group_by_run, latest_run_id, load_all_snapshots
    from authorship.train.loop import load_training_config

    parser = argparse.ArgumentParser(
        description="Check whether per-author accuracy tracks distinctive vocabulary "
        "shared between training works and the held-out work, rather than learned style."
    )
    parser.add_argument("--config", default=Path("configs/training.yaml"), type=Path)
    parser.add_argument("--authors-config", default=Path("configs/authors.yaml"), type=Path)
    parser.add_argument("--processed-dir", default=Path("data/processed"), type=Path)
    parser.add_argument("--snapshots-dir", default=Path("snapshots"), type=Path)
    parser.add_argument(
        "--final-eval-dir",
        default=Path("final_evaluation"),
        type=Path,
        help="holds final_test_metrics.json, for the overlap-vs-test-accuracy correlation",
    )
    parser.add_argument("--output-dir", default=Path("reports"), type=Path)
    parser.add_argument("--top-k", default=50, type=int)
    args = parser.parse_args()

    authors_cfg = load_authors_config(args.authors_config)
    training_config = load_training_config(args.config)
    chunk_size = training_config["data"]["chunk_size_tokens"]

    distinctive_vocab = author_distinctive_vocab(authors_cfg, args.processed_dir, top_k=args.top_k)
    overlap_rows = vocab_overlap_report(authors_cfg, args.processed_dir, distinctive_vocab)

    test_correlation = None
    final_metrics_files = sorted(Path(args.final_eval_dir).glob("*/final_test_metrics.json"))
    if final_metrics_files:
        result = json.loads(final_metrics_files[-1].read_text())
        test_correlation = correlate_overlap_with_accuracy(
            overlap_rows, result["per_author_test_accuracy"]
        )

    snapshots = load_all_snapshots(args.snapshots_dir)
    if not snapshots:
        print(f"No snapshots found under {args.snapshots_dir}", file=sys.stderr)
        sys.exit(1)
    runs = group_by_run(snapshots)
    snapshot_dir = runs[latest_run_id(runs)][-1]["dir"]

    dev_breakdown_rows = dev_shortcut_breakdown(
        authors_cfg, args.processed_dir, chunk_size, distinctive_vocab, args.config, snapshot_dir
    )

    report = render_shortcut_report(overlap_rows, test_correlation, dev_breakdown_rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "shortcut_diagnostic.md"
    report_path.write_text(report)

    data_path = args.output_dir / "shortcut_diagnostic.json"
    data_path.write_text(
        json.dumps(
            {
                "distinctive_vocab": distinctive_vocab,
                "overlap": overlap_rows,
                "test_correlation": test_correlation,
                "dev_breakdown": dev_breakdown_rows,
                "snapshot_used": str(snapshot_dir),
            },
            indent=2,
            sort_keys=True,
        )
    )
    print(f"Used snapshot: {snapshot_dir}")
    print(f"Wrote {report_path}")
    print(f"Wrote {data_path}")


def baseline_train_main() -> None:
    from authorship.baseline.train import run_baseline_training  # deferred: heavy import

    parser = argparse.ArgumentParser(
        description="Train the classical stylometric baseline (function-word frequencies "
        "+ logistic regression) on the same splits as the neural model."
    )
    parser.add_argument("--config", default=Path("configs/training.yaml"), type=Path)
    parser.add_argument("--top-n-function-words", default=150, type=int)
    parser.add_argument("--run-id", default=None, help="defaults to a UTC timestamp")
    parser.add_argument("--output-dir", default=Path("baseline_runs"), type=Path)
    parser.add_argument(
        "--include-heuristic-features",
        action="store_true",
        help="add sentence-length/lexical-diversity/punctuation-rate features "
        "alongside the function-word vector (journal section 17.4/22)",
    )
    args = parser.parse_args()

    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = run_baseline_training(
        args.config,
        run_id,
        args.top_n_function_words,
        args.output_dir,
        args.include_heuristic_features,
    )
    print(f"\nDone. Run written to {run_dir}")


def baseline_final_eval_main() -> None:
    from authorship.baseline.final_eval import AlreadyEvaluatedError, run_baseline_final_evaluation

    parser = argparse.ArgumentParser(
        description=(
            "One-time, blind evaluation of a baseline run against test_work data. "
            "Run exactly once per run -- see docs/project-journal.md section 9."
        )
    )
    parser.add_argument("--config", default=Path("configs/training.yaml"), type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-run even if a final test report already exists at --output-dir "
        "(compromises the test set's validity -- only for genuine re-runs, e.g. a code fix)",
    )
    args = parser.parse_args()

    try:
        result = run_baseline_final_evaluation(
            args.config, args.run_dir, args.output_dir, args.force
        )
    except AlreadyEvaluatedError as exc:
        print(f"Refusing to run: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"Final test accuracy: {result['test_accuracy']:.2%}")
    print(f"Wrote {args.output_dir / 'FINAL_TEST_REPORT.md'}")


def delta_train_main() -> None:
    from authorship.baseline.train_delta import FEATURE_TYPES, run_delta_training  # deferred

    parser = argparse.ArgumentParser(
        description="Train the Burrows' Delta baseline (z-scored nearest-profile "
        "distance) on either function-word or character-n-gram frequencies."
    )
    parser.add_argument("--config", default=Path("configs/training.yaml"), type=Path)
    parser.add_argument("--feature-type", required=True, choices=FEATURE_TYPES)
    parser.add_argument("--top-n-features", default=150, type=int)
    parser.add_argument("--char-n", default=4, type=int, help="only used when --feature-type char_ngrams")
    parser.add_argument("--run-id", default=None, help="defaults to a UTC timestamp")
    parser.add_argument("--output-dir", default=Path("baseline_runs"), type=Path)
    args = parser.parse_args()

    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = run_delta_training(
        args.config, run_id, args.feature_type, args.top_n_features, args.char_n, args.output_dir
    )
    print(f"\nDone. Run written to {run_dir}")


def delta_final_eval_main() -> None:
    from authorship.baseline.final_eval_delta import (
        AlreadyEvaluatedError,
        run_delta_final_evaluation,
    )

    parser = argparse.ArgumentParser(
        description=(
            "One-time, blind evaluation of a Delta run against test_work data. "
            "Run exactly once per run -- see docs/project-journal.md section 9."
        )
    )
    parser.add_argument("--config", default=Path("configs/training.yaml"), type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-run even if a final test report already exists at --output-dir "
        "(compromises the test set's validity -- only for genuine re-runs, e.g. a code fix)",
    )
    args = parser.parse_args()

    try:
        result = run_delta_final_evaluation(args.config, args.run_dir, args.output_dir, args.force)
    except AlreadyEvaluatedError as exc:
        print(f"Refusing to run: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"Final test accuracy: {result['test_accuracy']:.2%}")
    print(f"Wrote {args.output_dir / 'FINAL_TEST_REPORT.md'}")


def cv_main() -> None:
    from authorship.cv.report import summarize_cv
    from authorship.cv.runner import MODEL_TYPES, run_cross_validation  # deferred: heavy torch import

    parser = argparse.ArgumentParser(
        description="Leave-one-work-out-style validation cycling: rotate which work "
        "plays dev_work across several full retrains, per author, so dev accuracy "
        "becomes a distribution instead of one noisy sample."
    )
    parser.add_argument("--config", default=Path("configs/training.yaml"), type=Path)
    parser.add_argument("--folds", default=3, type=int)
    parser.add_argument("--work-dir", default=Path("cv_runs"), type=Path)
    parser.add_argument("--output-dir", default=Path("reports"), type=Path)
    parser.add_argument("--model-type", default="neural", choices=MODEL_TYPES)
    parser.add_argument("--top-n-features", default=150, type=int, help="ignored for model-type=neural")
    parser.add_argument("--char-n", default=4, type=int, help="only used for model-type=delta_char_ngrams")
    parser.add_argument(
        "--include-heuristic-features",
        action="store_true",
        help="only used for model-type=baseline -- see authorship-baseline-train",
    )
    args = parser.parse_args()

    fold_results = run_cross_validation(
        args.config,
        args.folds,
        args.work_dir,
        args.model_type,
        args.top_n_features,
        args.char_n,
        args.include_heuristic_features,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Filename includes model_type so runs for different model types don't
    # silently overwrite each other's summary -- see docs/project-journal.md
    # section 14 for why comparing them against each other is the point.
    report_path = args.output_dir / f"cv_summary_{args.model_type}.md"
    report_path.write_text(summarize_cv(fold_results))

    data_path = args.output_dir / f"cv_summary_{args.model_type}.json"
    data_path.write_text(json.dumps(fold_results, indent=2, sort_keys=True))

    print(f"Wrote {report_path}")
    print(f"Wrote {data_path}")
