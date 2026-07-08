from pathlib import Path

from authorship.data.manifest import (
    WorkRecord,
    build_manifest,
    load_manifest,
    sha256_of_file,
    verify_manifest,
    write_manifest,
)


def _make_record(raw_path: Path, processed_path: Path) -> WorkRecord:
    return WorkRecord(
        author="Test Author",
        slug="test_author",
        book_id=1,
        title="Test Work",
        is_dev_work=False,
        is_test_work=False,
        raw_path=str(raw_path),
        raw_sha256=sha256_of_file(raw_path),
        processed_path=str(processed_path),
        processed_sha256=sha256_of_file(processed_path),
    )


def test_sha256_changes_iff_content_changes(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("hello")
    h1 = sha256_of_file(f)
    h2 = sha256_of_file(f)
    assert h1 == h2

    f.write_text("hello!")
    h3 = sha256_of_file(f)
    assert h3 != h1


def test_manifest_round_trip(tmp_path):
    raw = tmp_path / "raw.txt"
    processed = tmp_path / "processed.txt"
    raw.write_text("raw content")
    processed.write_text("processed content")

    manifest = build_manifest([_make_record(raw, processed)])
    manifest_path = tmp_path / "manifest.json"
    write_manifest(manifest, manifest_path)

    loaded = load_manifest(manifest_path)
    assert loaded == manifest
    assert loaded["works"][0]["book_id"] == 1


def test_verify_manifest_detects_tampering(tmp_path):
    raw = tmp_path / "raw.txt"
    processed = tmp_path / "processed.txt"
    raw.write_text("raw content")
    processed.write_text("processed content")

    manifest = build_manifest([_make_record(raw, processed)])
    assert verify_manifest(manifest) == []

    processed.write_text("TAMPERED")
    problems = verify_manifest(manifest)
    assert len(problems) == 1
    assert "processed hash mismatch" in problems[0]


def test_verify_manifest_detects_missing_file(tmp_path):
    raw = tmp_path / "raw.txt"
    processed = tmp_path / "processed.txt"
    raw.write_text("raw content")
    processed.write_text("processed content")

    manifest = build_manifest([_make_record(raw, processed)])
    processed.unlink()

    problems = verify_manifest(manifest)
    assert any("missing processed file" in p for p in problems)
