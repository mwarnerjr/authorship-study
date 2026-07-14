"""Training loop: seeded, config-driven, captures milestone snapshots.

A snapshot is captured whenever validation accuracy hits a new best, on a
fixed epoch interval regardless of best-ness (so there's a real learning-
progression trail even between best-checkpoints), and always on the final
epoch (which also reports held-out dev accuracy).

Deliberately never loads the test split at all -- `build_excerpts` returns
it, but it's discarded immediately below. The only code path allowed to
touch test data is `authorship.eval.final_eval`, run once after training,
against a frozen snapshot. See docs/project-journal.md section 9 for why
this separation exists: dev_work is evaluated repeatedly here and used to
make decisions (which is fine for a dev set, and exactly what it's for),
but test_work must never be looked at during training/development or it
stops being a valid unbiased test set.
"""

from __future__ import annotations

from pathlib import Path

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from authorship.data.dataset import (
    AuthorshipDataset,
    build_excerpts,
    build_vocab,
    load_authors_config,
    split_train_val,
)
from authorship.data.manifest import load_manifest
from authorship.model.transformer import AuthorshipTransformer
from authorship.train.device import get_device
from authorship.train.evaluate import evaluate_model
from authorship.train.seed import set_seed
from authorship.train.snapshot import save_snapshot


def load_training_config(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def run_training(training_config_path: Path, run_id: str) -> Path:
    config = load_training_config(training_config_path)
    set_seed(config["seed"])
    device = get_device()

    authors_cfg = load_authors_config(config["data"]["authors_config"])
    processed_dir = Path(config["data"]["processed_dir"])
    chunk_size = config["data"]["chunk_size_tokens"]

    shortcut_vocab = None
    if config["data"].get("delexicalize"):
        from authorship.data.delexicalize import build_shortcut_vocab

        shortcut_vocab = build_shortcut_vocab(
            authors_cfg,
            processed_dir,
            top_k=config["data"].get("delexicalize_top_k", 200),
            min_count=config["data"].get("delexicalize_min_count", 5),
            exclude_top_n_global=config["data"].get("delexicalize_exclude_top_n_global", 150),
        )

    trainval, dev_excerpts, _test_excerpts_unused, label_names = build_excerpts(
        authors_cfg,
        processed_dir,
        chunk_size,
        max_excerpts_per_work=config["data"].get("max_excerpts_per_work"),
        min_train_words=authors_cfg.get("min_train_words"),
        seed=config["seed"],
        shortcut_vocab=shortcut_vocab,
    )
    del _test_excerpts_unused  # never touch test data during training -- see module docstring
    train_excerpts, val_excerpts = split_train_val(
        trainval, config["data"]["val_fraction"], config["seed"]
    )
    vocab = build_vocab(train_excerpts, config["data"]["max_vocab_size"])

    max_seq_len = config["model"]["max_seq_len"]
    train_ds = AuthorshipDataset(train_excerpts, vocab, max_seq_len)
    val_ds = AuthorshipDataset(val_excerpts, vocab, max_seq_len)
    dev_ds = AuthorshipDataset(dev_excerpts, vocab, max_seq_len)

    batch_size = config["train"]["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    dev_loader = DataLoader(dev_ds, batch_size=batch_size)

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

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["train"]["learning_rate"],
        weight_decay=config["train"]["weight_decay"],
    )
    criterion = nn.CrossEntropyLoss()

    data_manifest_path = processed_dir.parent / "manifest.json"
    data_manifest = load_manifest(data_manifest_path) if data_manifest_path.exists() else {}

    hparams = {
        **config,
        "vocab_size": len(vocab),
        "label_names": label_names,
        "delexicalize": shortcut_vocab is not None,
        "shortcut_vocab_size": len(shortcut_vocab) if shortcut_vocab is not None else 0,
    }

    snapshots_dir = Path(config["train"]["snapshots_dir"])
    snapshot_every = config["train"]["snapshot_every_n_epochs"]
    epochs = config["train"]["epochs"]
    best_val_accuracy = -1.0

    print(
        f"train={len(train_excerpts)} val={len(val_excerpts)} dev={len(dev_excerpts)} "
        f"vocab={len(vocab)} device={device}",
        flush=True,
    )

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_count = 0
        for input_ids, labels in train_loader:
            input_ids, labels = input_ids.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(input_ids)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * labels.size(0)
            epoch_count += labels.size(0)

        val_metrics = evaluate_model(model, val_loader, device, label_names)
        train_loss = epoch_loss / epoch_count

        metrics = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "per_author_val_accuracy": val_metrics["per_author_accuracy"],
        }

        is_best = val_metrics["accuracy"] > best_val_accuracy
        is_periodic = epoch % snapshot_every == 0
        is_final = epoch == epochs

        print(
            f"epoch {epoch}/{epochs} train_loss={train_loss:.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.2%}"
            + (" *best*" if is_best else ""),
            flush=True,
        )

        if is_best or is_periodic or is_final:
            # Evaluated at every captured milestone, not just the final epoch:
            # val accuracy alone hides overfitting to book-specific content
            # rather than authorial style (val excerpts share works with
            # train). The held-out dev-work trend across snapshots is the
            # signal that actually shows whether the model is learning
            # transferable style or just memorizing training documents.
            # This is dev_work, NOT test_work -- test data is never loaded
            # in this module at all (see docstring at top of file).
            dev_metrics = evaluate_model(model, dev_loader, device, label_names)
            metrics["dev_accuracy"] = dev_metrics["accuracy"]
            metrics["per_author_dev_accuracy"] = dev_metrics["per_author_accuracy"]
            print(f"  held-out dev_acc={dev_metrics['accuracy']:.2%}", flush=True)

            reason = "best" if is_best else ("final" if is_final else "periodic")
            snap_name = f"{run_id}_epoch{epoch:03d}_{reason}"
            save_snapshot(snapshots_dir / snap_name, model, hparams, metrics, data_manifest)

        if is_best:
            best_val_accuracy = val_metrics["accuracy"]

    return snapshots_dir
