# Authorship Attribution

Given a 300-token excerpt of English prose, predict which of 15 Project
Gutenberg authors wrote it.

This is an MLOps portfolio project, not an accuracy competition. The
point is a reproducible pipeline, an honest evaluation methodology, and
documented decision-making — including where the results are mixed,
where a model fails, and why. Four architecturally different models are
built and compared on identical data and splits; a fifth deliberately
breaks the best model to prove a diagnosis; a sixth combines two
follow-up improvements and is evaluated once, blind, at the end.

## Results

Five models, one-time blind test accuracy (evaluated exactly once each,
never re-run):

| Model | Test accuracy | Avg. per-author CV std |
|---|---:|---:|
| Logistic regression (function words) | **53.20%** (best average) | 12.7pp |
| Neural Transformer | 44.83% | 14.2pp |
| Burrows' Delta (character n-grams) | 33.52% | 8.5pp |
| Burrows' Delta (function words) | 28.90% | **7.5pp** (most stable) |
| Neural Transformer, delexicalized | 10.31% (diagnostic, not a competitor) | not CV'd |

Random chance across 15 authors is 6.67%.

**The headline finding isn't "which model wins"** — it's that there's a
real accuracy/stability tradeoff among the first four. Logistic
regression scores highest on average but its per-author accuracy swings
almost as much as the neural model's depending on which book gets held
out; Burrows' Delta is markedly more stable because it has no learned
weights to overfit a book-specific correlation with. No model wins on
both axes.

The delexicalized row isn't a competing baseline, it's a causal check:
masking the neural model's diagnosed shortcut vocabulary (recurring
character names, proper nouns) left dev accuracy unchanged but collapsed
test accuracy from 44.83% to 10.31% — most of the original model's test
performance was riding on exactly that shortcut.

**A sixth entry** exists on an augmented corpus (Bram Stoker's training
data extended with one more novel) with rule-based stylistic features
(sentence length, lexical diversity, punctuation rates) layered onto the
logistic-regression baseline: **56.12% test accuracy**, a confirmed
+2.92pp gain over the original baseline. Reported separately rather than
folded into the table above, since both the feature set and the corpus
changed relative to the first five models.

Disclosed limitations are treated as part of the project's rigor, not
hidden: Lewis Carroll's test set is a handful of excerpts from one short
work (his corpus is simply small), and Mary Shelley trains on a single
document (a candidate second work was rejected for containing a
non-authorial critical introduction, the same contamination risk
already caught once elsewhere in the corpus).

Full methodology, every experiment, and the reasoning behind each
decision: [`docs/architecture-decisions.md`](docs/architecture-decisions.md)
(start here) and [`docs/project-journal.md`](docs/project-journal.md)
(the complete decision log).

## Architecture, in brief

- **Data**: Project Gutenberg texts, cleaned of boilerplate, tokenized,
  and chunked into fixed-length excerpts. Each author's works are split
  into three roles — training, `dev_work` (inspected repeatedly during
  development), and `test_work` (touched exactly once, by a dedicated
  final-evaluation tool that refuses to overwrite its own report without
  an explicit override). The split is by whole document, never by
  excerpt, so no document leaks across train/dev/test.
- **Models**: a small Transformer encoder trained from scratch
  (embedding → positional encoding → encoder layers → mean-pool →
  linear head); a logistic-regression baseline over function-word
  frequencies; Burrows' Delta (a classical, non-learned,
  distance-based method) over both function words and character
  n-grams.
- **Reproducibility**: every processed data file is content-hashed into
  a manifest; every training run is seeded; every snapshot is
  self-contained (weights, hyperparameters, metrics, environment, and a
  copy of the data manifest).

## Setup

Requires Python 3.10+.

**Install PyTorch first, matching your own hardware** (CPU, CUDA, or
ROCm) — it's deliberately *not* listed in `pyproject.toml`, because
letting `pip` resolve a generic `torch` dependency risks silently
installing a CPU-only wheel even on a machine with a GPU. Follow
[pytorch.org](https://pytorch.org/get-started/locally/) for the command
matching your setup, then:

```bash
pip install -e ".[dev,monitor,baseline]"
```

- `dev` — pytest, for running the test suite
- `monitor` — matplotlib, for the training-report charts
- `baseline` — scikit-learn, for the logistic-regression/Delta models

## Usage

```bash
# Download + clean the corpus, write a content-hash manifest
authorship-ingest --authors-config configs/authors.yaml

# Train the neural model, snapshotting on best-dev / interval / final
authorship-train --config configs/training.yaml --run-id my_run

# Render a training report (dev-accuracy chart, overfitting check)
authorship-monitor

# Train the classical baseline (logistic regression over function words)
authorship-baseline-train --config configs/training.yaml --run-id my_baseline

# Leave-one-work-out cross-validation, any model type
authorship-cv --model-type neural --folds 3
authorship-cv --model-type baseline --folds 5

# One-time blind evaluation against test_work (refuses to overwrite
# an existing report unless --force is passed)
authorship-final-eval --snapshot-dir snapshots/my_run/<snapshot> --output-dir final_evaluation/my_run
authorship-baseline-final-eval --run-dir baseline_runs/my_baseline --output-dir final_evaluation/my_baseline
```

Every command has a `--help`. Thin wrappers for running without
installing the package live in `scripts/`.

## Testing

```bash
pytest tests/ -q
```

A CPU-only Docker image runs this same suite in CI on every push
(`Dockerfile`, `.github/workflows/ci.yml`) — it's scoped to testing
only, not training; real training uses whatever torch build matches
your own hardware, same as any local setup above.

## Project layout

```
src/authorship/       library code (ingest, data, model, train, eval, baseline, delta, cv, analysis)
configs/               author roster + book IDs, training hyperparameters
tests/                 pytest suite
docs/                  architecture decisions and the full project journal
reports/               generated analysis reports (cross-validation, confusion matrices, etc.)
snapshots/             training snapshots (weights excluded from git; metadata tracked)
final_evaluation/      one-time blind test results, one directory per evaluated run
```
