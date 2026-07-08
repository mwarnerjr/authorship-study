from pathlib import Path

from authorship.data.sufficiency import author_train_word_count, check_sufficiency


def _write_processed(processed_dir: Path, slug: str, book_id: int, word_count: int) -> None:
    path = processed_dir / slug / f"{book_id}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(" ".join(["word"] * word_count), encoding="utf-8")


def test_author_train_word_count_excludes_dev_and_test_work(tmp_path):
    _write_processed(tmp_path, "authora", 1, 100)
    _write_processed(tmp_path, "authora", 2, 8888)  # dev_work, must be excluded
    _write_processed(tmp_path, "authora", 3, 9999)  # test_work, must be excluded

    author = {
        "slug": "authora",
        "works": [{"book_id": 1}, {"book_id": 2}, {"book_id": 3}],
        "dev_work": 2,
        "test_work": 3,
    }
    assert author_train_word_count(author, tmp_path) == 100


def test_check_sufficiency_flags_only_authors_below_floor(tmp_path):
    _write_processed(tmp_path, "plenty", 1, 1000)
    _write_processed(tmp_path, "scarce", 1, 10)

    authors_cfg = {
        "min_train_words": 500,
        "authors": [
            {
                "name": "Plenty Author",
                "slug": "plenty",
                "works": [{"book_id": 1}],
                "dev_work": None,
                "test_work": None,
            },
            {
                "name": "Scarce Author",
                "slug": "scarce",
                "works": [{"book_id": 1}],
                "dev_work": None,
                "test_work": None,
            },
        ],
    }

    problems = check_sufficiency(authors_cfg, tmp_path)
    assert len(problems) == 1
    assert "Scarce Author" in problems[0]
    assert "Plenty Author" not in " ".join(problems)


def test_check_sufficiency_passes_when_everyone_clears_floor(tmp_path):
    _write_processed(tmp_path, "authora", 1, 1000)

    authors_cfg = {
        "min_train_words": 500,
        "authors": [
            {
                "name": "Author A",
                "slug": "authora",
                "works": [{"book_id": 1}],
                "dev_work": None,
                "test_work": None,
            },
        ],
    }
    assert check_sufficiency(authors_cfg, tmp_path) == []
