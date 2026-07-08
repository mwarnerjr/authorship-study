"""Content-hash manifest for the corpus: what was downloaded, from where,
and whether the cleaned text on disk still matches what training last saw.

This is the reproducibility anchor for the whole pipeline -- a snapshot's
`data_manifest.json` is a copy of this, so any later question of "what data
produced this model" has an exact, checkable answer.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path


def sha256_of_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class WorkRecord:
    author: str
    slug: str
    book_id: int
    title: str
    is_dev_work: bool
    is_test_work: bool
    raw_path: str
    raw_sha256: str
    processed_path: str
    processed_sha256: str


def build_manifest(records: list[WorkRecord]) -> dict:
    return {"works": [asdict(r) for r in records]}


def write_manifest(manifest: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True))


def load_manifest(path: Path) -> dict:
    return json.loads(path.read_text())


def verify_manifest(manifest: dict) -> list[str]:
    """Return human-readable problems; an empty list means everything matches."""
    problems: list[str] = []
    for work in manifest.get("works", []):
        raw_path = Path(work["raw_path"])
        if not raw_path.exists():
            problems.append(f"missing raw file: {raw_path}")
        elif sha256_of_file(raw_path) != work["raw_sha256"]:
            problems.append(f"raw hash mismatch: {raw_path}")

        processed_path = Path(work["processed_path"])
        if not processed_path.exists():
            problems.append(f"missing processed file: {processed_path}")
        elif sha256_of_file(processed_path) != work["processed_sha256"]:
            problems.append(f"processed hash mismatch: {processed_path}")
    return problems
