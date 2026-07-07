"""Training loop: seeded, config-driven, captures milestone snapshots.

A snapshot is captured whenever validation accuracy hits a new best, on a
fixed epoch interval regardless of best-ness (so there's a real learning-
progression trail even between best-checkpoints), and always on the final
epoch (which also reports held-out test accuracy).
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
from authorship.train.seed import set_seed
from authorship.train.snapshot import save_snapshot


def load_training_config(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def _evaluate(model, loader, device, label_names) -> dict:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    per_author_correct = {name: 0 for name in label_names}
    per_author_total = {name: 0 for name in label_names}
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for input_ids, labels in loader:
            input_ids, labels = input_ids.to(device), labels.to(device)
            logits = model(input_ids)
            loss = criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)
            preds = logits.argmax(dim=1)
            correct = preds == labels
            total_correct += correct.sum().item()
            total_count += labels.size(0)
            for label_id, is_correct in zip(labels.tolist(), correct.tolist()):
                name = label_names[label_id]
                per_author_total[name] += 1
                per_author_correct[name] += int(is_correct)

    per_author_accuracy = {
        name: (per_author_correct[name] / per_author_total[name]) if per_author_total[name] else None
        for name in label_names
    }
    return {
        "loss": total_loss / total_count,
        "accuracy": total_correct / total_count,
        "per_author_accuracy": per_author_accuracy,
    }


def run_training(training_config_path: Path, run_id: str) -> Path:
    config = load_training_config(training_config_path)
    set_seed(config["seed"])
    device = get_device()

    authors_cfg = load_authors_config(config["data"]["authors_config"])
    processed_dir = Path(config["data"]["processed_dir"])
    chunk_size = config["data"]["chunk_size_tokens"]

    trainval, test_excerpts, label_names = build_excerpts(authors_cfg, processed_dir, chunk_size)
    train_excerpts, val_excerpts = split_train_val(
        trainval, config["data"]["val_fraction"], config["seed"]
    )
    vocab = build_vocab(train_excerpts, config["data"]["max_vocab_size"])

    max_seq_len = config["model"]["max_seq_len"]
    train_ds = AuthorshipDataset(train_excerpts, vocab, max_seq_len)
    val_ds = AuthorshipDataset(val_excerpts, vocab, max_seq_len)
    test_ds = AuthorshipDataset(test_excerpts, vocab, max_seq_len)

    batch_size = config["train"]["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    test_loader = DataLoader(test_ds, batch_size=batch_size)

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

    hparams = {**config, "vocab_size": len(vocab), "label_names": label_names}

    snapshots_dir = Path(config["train"]["snapshots_dir"])
    snapshot_every = config["train"]["snapshot_every_n_epochs"]
    epochs = config["train"]["epochs"]
    best_val_accuracy = -1.0

    print(
        f"train={len(train_excerpts)} val={len(val_excerpts)} test={len(test_excerpts)} "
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

        val_metrics = _evaluate(model, val_loader, device, label_names)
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
            # train). The held-out-work test trend across snapshots is the
            # signal that actually shows whether the model is learning
            # transferable style or just memorizing training documents.
            test_metrics = _evaluate(model, test_loader, device, label_names)
            metrics["test_accuracy"] = test_metrics["accuracy"]
            metrics["per_author_test_accuracy"] = test_metrics["per_author_accuracy"]
            print(f"  held-out test_acc={test_metrics['accuracy']:.2%}", flush=True)

            reason = "best" if is_best else ("final" if is_final else "periodic")
            snap_name = f"{run_id}_epoch{epoch:03d}_{reason}"
            save_snapshot(snapshots_dir / snap_name, model, hparams, metrics, data_manifest)

        if is_best:
            best_val_accuracy = val_metrics["accuracy"]

    return snapshots_dir
