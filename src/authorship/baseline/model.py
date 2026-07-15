"""Trains and evaluates the classical stylometric baseline: a
regularized linear classifier (StandardScaler + multinomial
LogisticRegression) over function-word frequency vectors.

Unlike the neural training loop, this doesn't need a train/val split for
early stopping -- a regularized linear model converges to one stable
optimum without an epoch-vs-overfitting tradeoff, so it fits on the
entire trainval pool and evaluates once against dev. `evaluate_baseline`
is shared between that dev-time check and the one-time test evaluation
in `baseline/final_eval.py`, the same "one implementation scores both
identically" precedent as `train/evaluate.py::evaluate_model`.
"""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from authorship.baseline.features import build_feature_matrix
from authorship.data.dataset import Excerpt


def evaluate_baseline(
    pipeline: Pipeline,
    excerpts: list[Excerpt],
    function_words: list[str],
    label_names: list[str],
    include_heuristic: bool = False,
) -> dict:
    X, y = build_feature_matrix(excerpts, function_words, include_heuristic)
    if not X:
        return {"loss": None, "accuracy": 0.0, "per_author_accuracy": {n: None for n in label_names}}

    preds = pipeline.predict(X)
    probs = pipeline.predict_proba(X)
    loss = log_loss(y, probs, labels=list(range(len(label_names))))

    per_author_correct = {name: 0 for name in label_names}
    per_author_total = {name: 0 for name in label_names}
    correct = 0
    for true_label, pred_label in zip(y, preds):
        name = label_names[true_label]
        per_author_total[name] += 1
        if pred_label == true_label:
            per_author_correct[name] += 1
            correct += 1

    per_author_accuracy = {
        name: (per_author_correct[name] / per_author_total[name]) if per_author_total[name] else None
        for name in label_names
    }
    return {"loss": loss, "accuracy": correct / len(y), "per_author_accuracy": per_author_accuracy}


def train_baseline(
    train_excerpts: list[Excerpt],
    dev_excerpts: list[Excerpt],
    function_words: list[str],
    label_names: list[str],
    include_heuristic: bool = False,
) -> dict:
    X_train, y_train = build_feature_matrix(train_excerpts, function_words, include_heuristic)
    pipeline = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))])
    pipeline.fit(X_train, y_train)

    dev_metrics = evaluate_baseline(pipeline, dev_excerpts, function_words, label_names, include_heuristic)
    return {
        "pipeline": pipeline,
        "dev_accuracy": dev_metrics["accuracy"],
        "dev_loss": dev_metrics["loss"],
        "per_author_dev_accuracy": dev_metrics["per_author_accuracy"],
    }
