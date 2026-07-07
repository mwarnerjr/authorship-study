import torch

from authorship.model.transformer import AuthorshipTransformer
from authorship.train.snapshot import load_snapshot, save_snapshot


def _tiny_model() -> AuthorshipTransformer:
    return AuthorshipTransformer(
        vocab_size=50,
        num_labels=3,
        d_model=16,
        nhead=2,
        num_layers=1,
        dim_feedforward=32,
        dropout=0.0,
        max_seq_len=20,
    )


def test_save_snapshot_writes_all_files(tmp_path):
    model = _tiny_model()
    hparams = {"seed": 1}
    metrics = {
        "epoch": 1,
        "train_loss": 0.5,
        "val_loss": 0.4,
        "val_accuracy": 0.9,
        "per_author_val_accuracy": {"Author A": 0.9},
    }
    data_manifest = {"works": []}

    snapshot_dir = tmp_path / "run_epoch001_best"
    save_snapshot(snapshot_dir, model, hparams, metrics, data_manifest)

    for name in (
        "model.pt",
        "hparams.json",
        "metrics.json",
        "data_manifest.json",
        "environment.json",
        "REPORT.md",
    ):
        assert (snapshot_dir / name).exists()

    report = (snapshot_dir / "REPORT.md").read_text()
    assert "Author A" in report
    assert "90.00%" in report


def test_snapshot_round_trip_preserves_model_output(tmp_path):
    torch.manual_seed(0)
    model = _tiny_model()
    model.eval()
    dummy_input = torch.randint(low=0, high=50, size=(2, 20))
    with torch.no_grad():
        original_output = model(dummy_input)

    snapshot_dir = tmp_path / "run"
    save_snapshot(snapshot_dir, model, {}, {"epoch": 1}, {})

    fresh_model = _tiny_model()
    load_snapshot(snapshot_dir, fresh_model, map_location="cpu")
    fresh_model.eval()
    with torch.no_grad():
        loaded_output = fresh_model(dummy_input)

    assert torch.allclose(original_output, loaded_output)
