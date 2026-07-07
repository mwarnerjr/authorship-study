"""Command-line entry points: authorship-ingest, authorship-train."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

from authorship.data.dataset import load_authors_config
from authorship.data.manifest import WorkRecord, build_manifest, sha256_of_file, write_manifest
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

    if failures:
        print(f"\n{len(failures)} failures:", file=sys.stderr)
        for slug, book_id, msg in failures:
            print(f"  {slug} {book_id}: {msg}", file=sys.stderr)
        sys.exit(1)


def train_main() -> None:
    from authorship.train.loop import run_training  # deferred: heavy torch import

    parser = argparse.ArgumentParser(description="Train the authorship classifier.")
    parser.add_argument("--config", default=Path("configs/training.yaml"), type=Path)
    parser.add_argument("--run-id", default=None, help="defaults to a UTC timestamp")
    args = parser.parse_args()

    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    snapshots_dir = run_training(args.config, run_id)
    print(f"\nDone. Snapshots in {snapshots_dir}")
