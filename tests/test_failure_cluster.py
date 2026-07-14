import pytest

from authorship.analysis.failure_cluster import (
    confusion_asymmetry,
    delta_pairwise_distances,
    macro_average_accuracy,
    nearest_delta_neighbor,
    training_volume_vs_accuracy,
)


def test_macro_average_accuracy_skips_none_values():
    per_author = {"A": 1.0, "B": 0.5, "C": None}
    assert macro_average_accuracy(per_author) == 0.75


def test_macro_average_accuracy_empty_returns_zero():
    assert macro_average_accuracy({}) == 0.0


def _write_processed(processed_dir, slug, book_id, word_count):
    path = processed_dir / slug / f"{book_id}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(" ".join([f"{slug}word"] * word_count), encoding="utf-8")


def test_training_volume_vs_accuracy_pairs_words_with_accuracy(tmp_path):
    processed_dir = tmp_path / "processed"
    authors_cfg = {
        "authors": [
            {
                "name": "Rich Author",
                "slug": "rich",
                "works": [{"book_id": 1, "title": "T"}, {"book_id": 2, "title": "Dev"}, {"book_id": 3, "title": "Test"}],
                "dev_work": 2,
                "test_work": 3,
            },
            {
                "name": "Scarce Author",
                "slug": "scarce",
                "works": [{"book_id": 1, "title": "T"}, {"book_id": 2, "title": "Dev"}, {"book_id": 3, "title": "Test"}],
                "dev_work": 2,
                "test_work": 3,
            },
        ]
    }
    _write_processed(processed_dir, "rich", 1, 1000)
    _write_processed(processed_dir, "rich", 2, 50)
    _write_processed(processed_dir, "rich", 3, 50)
    _write_processed(processed_dir, "scarce", 1, 100)
    _write_processed(processed_dir, "scarce", 2, 50)
    _write_processed(processed_dir, "scarce", 3, 50)

    per_author_accuracy = {"Rich Author": 0.9, "Scarce Author": 0.1}
    result = training_volume_vs_accuracy(authors_cfg, processed_dir, per_author_accuracy)

    assert result["n"] == 2
    by_author = {row["author"]: row for row in result["per_author"]}
    assert by_author["Rich Author"]["training_words"] == 1000
    assert by_author["Scarce Author"]["training_words"] == 100
    assert result["r"] == pytest.approx(1.0)  # more training words, higher accuracy -- perfect positive correlation


def test_training_volume_vs_accuracy_skips_authors_missing_accuracy(tmp_path):
    processed_dir = tmp_path / "processed"
    authors_cfg = {
        "authors": [
            {
                "name": "Author A",
                "slug": "a",
                "works": [{"book_id": 1, "title": "T"}, {"book_id": 2, "title": "Dev"}, {"book_id": 3, "title": "Test"}],
                "dev_work": 2,
                "test_work": 3,
            }
        ]
    }
    _write_processed(processed_dir, "a", 1, 100)
    _write_processed(processed_dir, "a", 2, 50)
    _write_processed(processed_dir, "a", 3, 50)

    result = training_volume_vs_accuracy(authors_cfg, processed_dir, {})
    assert result["n"] == 0
    assert result["r"] is None


def test_delta_pairwise_distances_and_nearest_neighbor():
    # A and B are identical profiles (distance 0); C is far from both.
    profiles = {
        "A": [1.0, 1.0],
        "B": [1.0, 1.0],
        "C": [10.0, 10.0],
    }
    means = [4.0, 4.0]
    stds = [1.0, 1.0]

    distances = delta_pairwise_distances(profiles, means, stds)
    assert distances["A"]["B"] == 0.0
    assert distances["A"]["C"] > distances["A"]["B"]

    neighbor, dist = nearest_delta_neighbor(distances, "A")
    assert neighbor == "B"
    assert dist == 0.0


def test_delta_pairwise_distances_restricted_to_subset():
    profiles = {"A": [1.0], "B": [2.0], "C": [100.0]}
    means = [0.0]
    stds = [1.0]
    distances = delta_pairwise_distances(profiles, means, stds, authors=["A", "B"])
    assert set(distances) == {"A", "B"}
    assert "C" not in distances["A"]


def test_confusion_asymmetry_flags_mutual_vs_sink():
    matrix = {
        "label_names": ["A", "B", "C"],
        "counts": {
            "A": {"A": 10, "B": 5, "C": 0},
            "B": {"A": 6, "B": 10, "C": 0},   # A<->B roughly mutual
            "C": {"A": 0, "B": 40, "C": 5},   # C->B one-directional "sink"
        },
    }
    rows = confusion_asymmetry(matrix)
    by_pair = {frozenset([r["author_a"], r["author_b"]]): r for r in rows}

    ab = by_pair[frozenset(["A", "B"])]
    assert ab["asymmetry_ratio"] < 0.6  # roughly symmetric (6 vs 5)

    bc = by_pair[frozenset(["B", "C"])]
    assert bc["asymmetry_ratio"] == 1.0  # fully one-directional (40 vs 0)

    # sorted by total confusion volume descending
    assert rows[0]["total"] >= rows[-1]["total"]
