"""Shared evaluation loop: overall + per-author loss/accuracy for a
DataLoader. Used both by the training loop (against dev_work, repeatedly)
and by `authorship.eval.final_eval` (against test_work, exactly once) --
one implementation so both are scored identically.
"""

from __future__ import annotations

import torch
from torch import nn


def evaluate_model(model, loader, device, label_names: list[str]) -> dict:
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


def predict_labels(model, loader, device) -> list[int]:
    """Predicted label ids in dataset order (loader must not shuffle).
    Used by diagnostics that need per-excerpt predictions rather than
    the aggregate stats `evaluate_model` returns."""
    model.eval()
    preds: list[int] = []
    with torch.no_grad():
        for input_ids, _labels in loader:
            input_ids = input_ids.to(device)
            logits = model(input_ids)
            preds.extend(logits.argmax(dim=1).cpu().tolist())
    return preds
