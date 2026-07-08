import json
import os
from pathlib import Path

from authorship.monitor.report import (
    detect_overfitting_trend,
    group_by_run,
    latest_run_id,
    load_all_snapshots,
    load_final_test_results,
    per_author_volume_vs_accuracy,
)


def _write_snapshot(snapshots_dir: Path, name: str, metrics: dict) -> None:
    d = snapshots_dir / name
    d.mkdir(parents=True)
    (d / "metrics.json").write_text(json.dumps(metrics))


def test_load_all_snapshots_parses_run_id_epoch_reason(tmp_path):
    _write_snapshot(tmp_path, "full_run_v2_epoch005_periodic", {"epoch": 5, "val_accuracy": 0.8})
    _write_snapshot(tmp_path, "full_run_v2_epoch020_final", {"epoch": 20, "val_accuracy": 0.9})
    (tmp_path / "not_a_snapshot_dir").mkdir()

    snapshots = load_all_snapshots(tmp_path)
    assert len(snapshots) == 2
    assert {s["run_id"] for s in snapshots} == {"full_run_v2"}
    by_epoch = {s["epoch"]: s for s in snapshots}
    assert by_epoch[5]["reason"] == "periodic"
    assert by_epoch[20]["reason"] == "final"


def test_group_by_run_sorts_by_epoch(tmp_path):
    _write_snapshot(tmp_path, "run_a_epoch010_best", {"epoch": 10, "val_accuracy": 0.9})
    _write_snapshot(tmp_path, "run_a_epoch002_best", {"epoch": 2, "val_accuracy": 0.7})
    _write_snapshot(tmp_path, "run_b_epoch001_best", {"epoch": 1, "val_accuracy": 0.5})

    runs = group_by_run(load_all_snapshots(tmp_path))
    assert list(runs.keys()) == ["run_a", "run_b"] or set(runs.keys()) == {"run_a", "run_b"}
    assert [s["epoch"] for s in runs["run_a"]] == [2, 10]


def _epoch(epoch, val_accuracy, dev_accuracy=None):
    return {"epoch": epoch, "val_accuracy": val_accuracy, "dev_accuracy": dev_accuracy}


def test_detect_overfitting_trend_fires_on_widening_gap():
    # dev accuracy peaks early then flatlines while val keeps climbing --
    # the val-dev gap widens even though val was already high at the peak
    # (the real Phase-1 pattern: val 93%->95%, dev 45%->42%).
    run = [
        _epoch(1, 0.75, 0.30),
        _epoch(2, 0.85, 0.40),
        _epoch(8, 0.93, 0.45),  # gap at peak: 0.48
        _epoch(15, 0.96, 0.40),
        _epoch(20, 0.97, 0.42),  # gap at final: 0.55
    ]
    trend = detect_overfitting_trend(run, min_gap_widening=0.03, min_epoch_gap=3)
    assert trend is not None
    assert trend["peak_dev_epoch"] == 8
    assert trend["final_epoch"] == 20
    assert trend["gap_widening"] > 0.03


def test_detect_overfitting_trend_quiet_on_healthy_run():
    # val and dev both climb together, gap stays roughly constant -- no divergence to flag.
    run = [
        _epoch(1, 0.75, 0.30),
        _epoch(10, 0.85, 0.55),
        _epoch(20, 0.90, 0.65),
    ]
    assert detect_overfitting_trend(run) is None


def test_detect_overfitting_trend_quiet_when_peak_is_final_epoch():
    # dev accuracy is still improving at the last epoch -- peak == final,
    # so there's no "after the peak" window to have diverged in.
    run = [_epoch(1, 0.75, 0.30), _epoch(10, 0.85, 0.40), _epoch(20, 0.94, 0.45)]
    assert detect_overfitting_trend(run) is None


def test_detect_overfitting_trend_none_with_insufficient_history():
    assert detect_overfitting_trend([_epoch(1, 0.75, 0.30)]) is None
    assert detect_overfitting_trend([_epoch(1, 0.75, None), _epoch(2, 0.8, None)]) is None


def test_load_all_snapshots_normalizes_legacy_test_accuracy_to_dev(tmp_path):
    # Pre-Phase-2-fix snapshots recorded "test_accuracy" for what was really
    # dev-set data (see docs/project-journal.md section 9). They must still
    # render, correctly relabeled, rather than silently vanish.
    _write_snapshot(
        tmp_path,
        "full_run_epoch008_best",
        {
            "epoch": 8,
            "val_accuracy": 0.93,
            "test_accuracy": 0.4466,
            "per_author_test_accuracy": {"Author A": 0.5},
        },
    )
    snap = load_all_snapshots(tmp_path)[0]
    assert snap["dev_accuracy"] == 0.4466
    assert snap["per_author_dev_accuracy"] == {"Author A": 0.5}


def test_load_final_test_results_reads_final_eval_output(tmp_path):
    eval_dir = tmp_path / "full_run_v4"
    eval_dir.mkdir(parents=True)
    (eval_dir / "final_test_metrics.json").write_text(json.dumps({"test_accuracy": 0.62}))
    (tmp_path / "not_an_eval_dir").mkdir()

    results = load_final_test_results(tmp_path)
    assert results == {"full_run_v4": {"test_accuracy": 0.62}}


def test_load_final_test_results_empty_when_dir_missing(tmp_path):
    assert load_final_test_results(tmp_path / "does_not_exist") == {}


def test_latest_run_id_uses_mtime_not_epoch_count_or_name_order(tmp_path):
    # both runs tie on max epoch (20) -- alphabetically "run_a" would be
    # picked by a naive max-epoch-then-first heuristic, but "run_b" is the
    # one actually written most recently and must win.
    _write_snapshot(tmp_path, "run_a_epoch020_final", {"epoch": 20, "val_accuracy": 0.9})
    older = (tmp_path / "run_a_epoch020_final" / "metrics.json").stat().st_mtime
    os.utime(tmp_path / "run_a_epoch020_final" / "metrics.json", (older - 100, older - 100))

    _write_snapshot(tmp_path, "run_b_epoch020_final", {"epoch": 20, "val_accuracy": 0.8})

    runs = group_by_run(load_all_snapshots(tmp_path))
    assert latest_run_id(runs) == "run_b"


def test_per_author_volume_vs_accuracy_joins_and_sorts_worst_first(tmp_path):
    for slug, book_id, n_words in [("authora", 1, 1000), ("authorb", 1, 50)]:
        p = tmp_path / slug / f"{book_id}.txt"
        p.parent.mkdir(parents=True)
        p.write_text(" ".join(["word"] * n_words))

    authors_cfg = {
        "authors": [
            {
                "name": "Author A",
                "slug": "authora",
                "works": [{"book_id": 1}],
                "dev_work": None,
                "test_work": None,
            },
            {
                "name": "Author B",
                "slug": "authorb",
                "works": [{"book_id": 1}],
                "dev_work": None,
                "test_work": None,
            },
        ]
    }
    snapshot = {"per_author_dev_accuracy": {"Author A": 0.9, "Author B": 0.1}}

    rows = per_author_volume_vs_accuracy(authors_cfg, tmp_path, snapshot)
    assert [r["author"] for r in rows] == ["Author B", "Author A"]
    assert rows[0]["train_words"] == 50
    assert rows[1]["train_words"] == 1000
