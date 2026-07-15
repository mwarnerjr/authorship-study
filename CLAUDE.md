# Authorship Attribution — project index

Read this first, every session. It exists to keep future sessions from
re-deriving structure/decisions that are already settled — treat it as
the map, and go to the named file/line only when a task actually needs it.

## What this is

An authorship-attribution classifier (small PyTorch Transformer encoder,
trained on Project Gutenberg texts from 15 authors) built as an MLOps
portfolio project for a mid-level MLOps Engineer / national-security ML
role. The point is reproducibility, honest methodology, and documented
decision-making — not squeezing out max accuracy. Disclosed limitations
(e.g. Carroll's tiny test set, Shelley's single training work) are
treated as a feature of the project's rigor, not something to hide.

## Current state

5 commits so far: core pipeline → journal → sufficiency gate/monitoring/
Poe→Kipling swap → dev/test methodology fix → Phases 3-10 (shortcut
diagnostic + capping + validation cycling §11; logistic-regression
baseline §12; Burrows' Delta + char n-grams §13; CV extended to the
classical models §15; delexicalization of the neural model §17;
work-level aggregated dev accuracy + confusion matrix + failure-cluster
diagnostics §19; CI/CD §21), all in commit `b25d846`. Phases 11-12
(heuristic features on the baseline §22; Bram Stoker data augmentation
§23) are implemented, tested, and run against the real corpus, but
**not yet committed** — check `git status`.

Five models, one-time test accuracy each (do not re-run these evals,
see below) — evaluated on the **original, pre-Phase-12 corpus** (Stoker
still 5 works, no *Snake's Pass*):

| Model | Test accuracy | Avg. per-author std across 5 CV folds |
|---|---:|---:|
| Logistic regression (function words) | 53.20% | 12.7pp |
| Neural Transformer | 44.83% | 14.2pp |
| Delta (character n-grams) | 33.52% | 8.5pp |
| Delta (function words) | 28.90% | **7.5pp** (most stable) |
| Neural Transformer, delexicalized | 10.31% (worst) | not CV'd |

**A sixth, current-best entry exists on the augmented corpus** (Stoker's
works now include *The Snake's Pass*, §23): logistic regression +
heuristic features, one-time test accuracy **56.12%** (§23.6) — not
directly comparable to the five above on a pure same-data basis, since
both the feature set *and* the corpus changed versus `baseline_v1`.
Reported separately, not folded into the table above, for that reason.

There's a real accuracy/stability tradeoff among the first four, not a
single winner: logistic regression scores highest on average but its
accuracy still swings a lot depending which book is held out (barely
better than the neural model); Delta scores lower on average but is
roughly twice as stable, because it can't concentrate weight on a
book-specific correlation the way a learned classifier can (§13.3,
§15.1). H.P. Lovecraft is the one author who scores well under every
method (§13.4).

The fifth model is not a competing baseline — it's a diagnostic.
Masking the neural model's diagnosed shortcut vocabulary (proper nouns,
recurring names, §11.1, §17.2) left dev accuracy unchanged (~41.7%) but
collapsed test accuracy from 44.83% to 10.31% (§17.3): most of the
original neural model's test performance was riding on exactly the
shortcut this project flagged. A pretrained BERT-style encoder was
considered and rejected instead of this (§17.1) — it would likely have
leaned harder on the same shortcut, not fixed it.

All the numbers above are **excerpt-level** (isolated 300-token
fragments). Phase 8 (§19) checked whether that's understating real
performance by majority-voting predictions across all excerpts from the
same held-out `dev_work` — it is: 41.42%→66.67% for logistic regression,
41.77%→60.00% for the neural model (dev-only; `test_work` can't be
re-scored this way without violating the one-time-eval rule, since raw
per-excerpt test predictions were never saved). Most of the remaining
work-level errors are the *same* wrong author under both architectures
(Melville↔Hawthorne, Brontë→Austen) — not noise, but not uniformly the
same *kind* of finding either (§19.6 below).

A critique of the confusion matrix (§19.5) argued this failure cluster
(Brontë, Melville, Hawthorne, Shelley, Wilde) reflects a genre/register
confound — style-as-shortcut, analogous to §11.1's proper-noun shortcut.
Four follow-up checks (§19.6, `analysis/failure_cluster.py`) partially
confirmed and partially refined that: Melville↔Hawthorne is a genuine,
confirmed-three-independent-ways mutual overlap (matching Delta nearest
neighbors, near-symmetric confusion traffic, both architectures). But
Brontë — the single biggest driver of the depressed aggregate, with the
*most* dev excerpts of any author (922) — is not genuinely close to
Austen in raw Delta feature space (her nearest Delta neighbor is
Dickens), and her confusions are strongly one-directional (asymmetry
ratio 0.90-1.00): a "sink" pattern, not mutual overlap. Training-data
volume doesn't correlate with accuracy either way (r≈-0.17, n=15) — ruled
out as the explanation. Net: one real genre-driven pair confirmed, one
apparent pair (Brontë/Austen) refuted by classifier-independent evidence
— a more precise story than either "it's all genre confound" or "it's
all noise."

Docker/CI-CD (§21) is done: a CI-only, CPU-only `Dockerfile` (no ROCm —
that stays local, tied to this machine's GPU) plus
`.github/workflows/ci.yml` (GitHub Actions, builds the image and runs
the suite on push/PR). Locally verified — `docker build` + `docker run`
both succeed, all 84 tests pass in the container in ~3s — but not yet
exercised by a real GitHub Actions run, since no git remote is
configured for this repo yet.

Two more accuracy levers were tried (§22-23), both dev/CV-only, neither
final-eval'd yet. **Heuristic features** (sentence length, lexical
diversity, punctuation rates) layered onto the logistic-regression
baseline: a real but modest gain, confirmed by CV (unweighted mean of
per-author rotated CV means 52.19%→53.71%, 13/15 authors up; single-run
dev accuracy 41.42%→44.44%). **Targeted data augmentation** added
*The Snake's Pass* to Bram Stoker's training pool (he was consistently
weakest-or-near-weakest across all four model families' CV tables,
unlike Stevenson or Melville, both already explained by other means).
Result was model-dependent: logistic regression improved substantially
(32.6%→44.0% CV), both Delta variants stayed flat (no learned weights to
exploit extra text), and the neural model slightly declined on the
directly-comparable folds (18.9%→16.2%) — evidence the gain is about a
learned classifier's capacity to fit a better boundary, not about the
added text making Stoker's style more distinctive in any
feature-agnostic sense. The two levers were then combined into one
retrain (§23.5) — logistic regression + heuristic features on the
corpus including *The Snake's Pass* — giving 54.17%, the best of the
four conditions tested (52.19% original / 53.72% heuristics-only /
52.29% augmentation-only). But the combined gain over heuristics-alone
is concentrated almost entirely in Stoker himself (37.3%→50.3%), not a
broad roster-wide lift — nearly every other author is flat or a hair
lower under the combined recipe on dev/CV. **This recipe was then
final-eval'd once, by explicit request (§23.6): 56.12% test accuracy —
a real, confirmed +2.92pp over the original 53.20% baseline.** Stoker's
actual test-book accuracy went 64.53%→77.03% (+12.5pp, bigger than CV
projected), and — a genuine surprise — H.G. Wells moved even more
(48.80%→61.60%, +12.8pp) despite not being the augmentation target.
Not uniformly positive: Lewis Carroll dropped sharply (66.67%→42.86%),
plausibly amplified by his already-disclosed tiny test set (§9.3)
rather than a real regression. This is now the project's actual
highest one-time test accuracy, on the augmented corpus. A follow-up
check (§23.7) found the combined recipe's excerpt-level dev gain
(41.42%→44.79%) does **not** survive at the work level — majority-vote
accuracy is unchanged at 66.67%, with all 15 dev works getting the
identical prediction (right or wrong) as the original model. The
excerpt-level gain was real but too small to flip any single work's
vote.

## The one concept to never re-derive: dev vs. test

- `dev_work` (per author, in `configs/authors.yaml`) is evaluated at
  every training snapshot and used to make real decisions (author swaps,
  detector thresholds, etc.) — a dev/monitoring set, not a test set.
- `test_work` is touched exactly once, by `authorship-final-eval`, which
  refuses to overwrite an existing `FINAL_TEST_REPORT.md` unless
  `--force` is passed. The training loop (`train/loop.py`) never loads
  test data at all — this is structural, not just convention.
- Canonical explanations live in the docstrings of
  `src/authorship/data/dataset.py`, `src/authorship/train/loop.py`, and
  `src/authorship/eval/final_eval.py` — read one of those instead of
  re-explaining the split from scratch.
- The finding that made this matter: per-author dev accuracy and
  per-author test accuracy correlate at r = **-0.198** — dev accuracy is
  not predictive of test accuracy per author. See journal §9.5.

## Directory guide

Read freely: `src/authorship/**`, `tests/**`, `configs/*.yaml`, `pyproject.toml`.

Regenerable build output — don't enumerate or read by default:
- `data/raw/`, `data/processed/` — gitignored, ~33M each, rebuilt via `authorship-ingest`.
- `snapshots/*/model.pt` — gitignored, ~1.3G across 46 snapshot dirs, rebuilt via `authorship-train`.
- Each snapshot dir's `metrics.json`/`hparams.json`/`REPORT.md` are small text files — fine to read directly when relevant.

Narrative/reference, not code: `docs/project-journal.md` (full decision log), `docs/architecture-decisions.md` (one-level-up summary of the four competing models, their tradeoffs, and open paths forward — read this first if you've lost the thread), `reports/latest/index.md`, `final_evaluation/*/FINAL_TEST_REPORT.md`.

CI/CD: `Dockerfile` + `.dockerignore` (repo root) — CI-only, CPU-only test-runner image, not a training environment (journal §21.1). `.github/workflows/ci.yml` — GitHub Actions, builds the image and runs the suite on push/PR; not yet exercised by a real run since no git remote is configured.

## Module map (`src/authorship/`)

- `cli.py` — the 10 CLI entry points (`ingest_main`, `train_main`, `monitor_main`, `final_eval_main`, `diagnose_shortcuts_main`, `cv_main`, `baseline_train_main`, `baseline_final_eval_main`, `delta_train_main`, `delta_final_eval_main`); heavy imports deferred inside each.
- `ingest/gutenberg_client.py` — downloads raw PG texts; mirror fallback + retry (primary `gutenberg.org` is unreachable from this machine, see below).
- `ingest/clean.py` — strips PG boilerplate/license text/illustration captions from raw downloads.
- `data/dataset.py` — tokenization, vocab, chunking, and the train/dev/test work-level split (docstring is the canonical split explanation).
- `data/manifest.py` — content-hash manifest builder/writer/verifier for the corpus (reproducibility anchor; copied into each snapshot's `data_manifest.json`).
- `data/sufficiency.py` — per-author word-count floor (`min_train_words` in `authors.yaml`); `training_word_count_for(author, processed_dir, excluded_book_ids)` is the general primitive, reused by capping and CV fold-planning. Motivated by the real Poe 0%-accuracy incident (journal §7.2).
- `data/capping.py` — caps any training work at `max_excerpts_per_work` excerpts (seeded shuffle-then-slice) so one long book can't dominate an author's pool; exempts single-training-work authors and anyone the cap would drop below the floor (journal §11.2).
- `data/token_stats.py` — corpus-wide training-only token AND character-n-gram counting, shared by `analysis/vocab_overlap.py` (excludes the top-N as probable function words), `baseline/features.py` (uses that top-N set as its entire feature space), and `baseline/train_delta.py`.
- `data/delexicalize.py` — masks each author's diagnosed shortcut vocabulary (reuses `analysis/vocab_overlap.py::author_distinctive_vocab`, unioned across authors) with a single `<shortcut>` placeholder token, applied uniformly to train/dev/test via `build_excerpts(..., shortcut_vocab=...)`. Opt-in via `data.delexicalize` in a training config (journal §17.2); `train/loop.py` and `eval/final_eval.py` both dispatch on the same flag so masking is guaranteed consistent between training and the one-time test evaluation.
- `model/transformer.py` — the classifier: embedding → sinusoidal positional encoding → N encoder layers → mean-pool → linear head.
- `train/loop.py` — seeded, config-driven training loop; snapshots on new-best-dev, on a fixed interval, and on the final epoch; never loads `test_work`.
- `train/evaluate.py` — shared eval function (loss/accuracy, overall + per-author) used both during training (vs. dev) and by final_eval (vs. test); `predict_labels()` returns raw per-excerpt predictions for diagnostics that need them.
- `train/snapshot.py` — save/load self-contained snapshot dirs (weights, hparams, metrics, manifest, environment, human-readable report).
- `train/device.py` — GPU device selection; hard ROCm override (see gotchas).
- `train/seed.py` — deterministic seeding (python/numpy/torch).
- `eval/final_eval.py` — the one-time blind test evaluator; only code path allowed to touch `test_work`.
- `monitor/report.py` — reads snapshot history + authors config from disk (no coupling to the training loop); renders the markdown/chart report and runs the overfitting-trend detector.
- `analysis/vocab_overlap.py` — shortcut-learning diagnostic: per-author distinctive vocabulary, its overlap with the held-out work, and a dev-only per-excerpt correct-vs-incorrect breakdown by token presence (journal §11.1). Deliberately dev-only — never touches `test_work`.
- `analysis/work_level_eval.py` — majority-votes excerpt predictions by `(author, book_id)` to get a whole-document accuracy, vs. every other number in this project which is excerpt-level (journal §19). `neural_dev_predictions(snapshot_dir)` reconstructs its config from that snapshot's own `hparams.json`, not an external `--config` path — `configs/training.yaml` is a shared file edited in place across phases, and re-reading a drifted live config for an older snapshot silently rebuilds a mismatched vocabulary (§19.2). Also has `build_confusion_matrix`/`render_confusion_matrix` — a full true-author × predicted-author excerpt tally, built from predictions the two functions above already produce, no new model runs needed (§19.5). Deliberately dev-only, same reason as `vocab_overlap.py`.
- `analysis/failure_cluster.py` — four follow-up diagnostics on the confusion matrix (journal §19.6): `macro_average_accuracy` (unweighted per-author mean, vs. the usual excerpt-weighted aggregate); `training_volume_vs_accuracy` (reuses `data/sufficiency.py::author_train_word_count` + `vocab_overlap.py::pearson_correlation`); `delta_pairwise_distances`/`nearest_delta_neighbor`/`load_delta_profiles` (reuses an existing Delta run's *already-persisted* `profiles.json`/`zscore_stats.json` — no retraining — to check whether a classifier's confusion reflects real feature-space proximity or a learned artifact); `confusion_asymmetry` (mutual overlap vs. one-directional "sink," on `build_confusion_matrix`'s output). All read already-computed/persisted numbers; the test-accuracy macro-average path only re-reads already-written `final_test_metrics.json`, never re-scores `test_work`.
- `cv/plan.py`, `cv/runner.py`, `cv/report.py` — leave-one-work-out validation cycling: rotate which non-test work plays `dev_work` per author across full retrains, falling back to the original assignment when rotation would violate the sufficiency floor (journal §11.3). `test_work` is never a rotation candidate. `runner.py`'s `model_type` param (`neural`/`baseline`/`delta_function_words`/`delta_char_ngrams`, journal §15) dispatches to whichever training function applies — the neural branch is unchanged from Phase 3.
- `baseline/features.py` — relative-frequency vectorizers for both function words (`select_function_words`/`excerpt_feature_vector`) and character n-grams (`char_ngrams`/`select_char_ngrams`/`excerpt_char_ngram_vector`, journal §13.1). `build_feature_matrix`'s `include_heuristic` flag concatenates `baseline/heuristics.py`'s vector onto the function-word vector (journal §22).
- `baseline/heuristics.py` — seven rule-based stylistic features (sentence-length mean/std, type-token ratio, average word length, comma/question/exclamation rates), computed entirely from `Excerpt.tokens` (no raw-text field exists on `Excerpt`; sentence boundaries are recovered from the sentence-ending punctuation tokens `tokenize()` already preserves). Opt-in via `include_heuristic_features` in `baseline/train.py`/`final_eval.py`/`cv/runner.py`, recorded in `hparams.json` and read back at eval time rather than re-specified (same fix pattern as §19.2's config-drift bug, journal §22.1).
- `baseline/model.py`, `train.py`, `final_eval.py` — the logistic-regression baseline (journal §12): reuses `build_excerpts` for identical splits, reuses `eval/final_eval.py`'s `AlreadyEvaluatedError` guard and result schema. Currently the best-performing model (53.20% test accuracy).
- `baseline/delta.py`, `train_delta.py`, `final_eval_delta.py` — Burrows' Delta (z-scored nearest-author-profile distance, journal §13): feature-agnostic (works with either vectorizer above via a `vectorize_fn` closure), no new dependency. Underperformed the logistic regression (28.90%/33.52% vs. 53.20%) because it was adapted to excerpt-level scoring rather than its native whole-document granularity — see §13.3 before assuming Delta is simply worse in general.

## CLI entry points

| Command | Purpose | Key flags |
|---|---|---|
| `authorship-ingest` | Download + clean corpus, write manifest, run sufficiency gate | `--authors-config`, `--processed-dir` |
| `authorship-train` | Train one run, snapshot as it goes | `--config`, `--run-id` (defaults to UTC timestamp); `--config`'s `data.delexicalize` flag masks the shortcut vocabulary (see `configs/training_delexicalized.yaml`) |
| `authorship-monitor` | Read snapshot history + final-eval results, render `reports/` | `--snapshots-dir`, `--output-dir`, `--final-eval-dir` |
| `authorship-final-eval` | One-time blind test evaluation of a frozen snapshot | `--snapshot-dir` (required), `--output-dir` (required), `--force`; reads `data.delexicalize` from the same training config to keep masking consistent with training |
| `authorship-diagnose-shortcuts` | Distinctive-vocabulary overlap + dev-only shortcut check | `--config`, `--snapshots-dir`, `--final-eval-dir` |
| `authorship-cv` | Leave-one-work-out validation cycling, any model type | `--model-type` (neural/baseline/delta_*), `--folds` (default 3), `--work-dir`, `--include-heuristic-features` (baseline only) |
| `authorship-baseline-train` | Train the function-word + logistic-regression baseline | `--config`, `--top-n-function-words` (default 150), `--run-id`, `--include-heuristic-features` (journal §22) |
| `authorship-baseline-final-eval` | One-time blind test evaluation of a baseline run | `--run-dir` (required), `--output-dir` (required), `--force` |
| `authorship-delta-train` | Train Burrows' Delta (function words or char n-grams) | `--feature-type` (required), `--top-n-features`, `--char-n`, `--run-id` |
| `authorship-delta-final-eval` | One-time blind test evaluation of a Delta run | `--run-dir` (required), `--output-dir` (required), `--force` |

Thin wrappers for the no-install case live in `scripts/*.py` (same names, call the same `*_main` functions).

## Environment gotchas (already debugged once — don't re-discover)

- The venv lives at `/home/m/Downloads/pytorch_env` (~12GB, ROCm torch)
  but is symlinked into the project as `.venv`. **Always invoke it via
  the relative `.venv/bin/...` path**, not the absolute Downloads path —
  the absolute path trips the Bash sandbox's path-boundary check on
  every call (allowlist entries don't fix this, only the symlink does).
  Same one-line symlink trick works for any future sibling project that
  needs this same environment: `ln -s /home/m/Downloads/pytorch_env
  /path/to/other/project/.venv`.
- ROCm on this machine needs `HSA_OVERRIDE_GFX_VERSION=10.3.0` **hard-set**
  (not `setdefault`) in `train/device.py` — the ambient `~/.bashrc` value
  of `10.3.1` is wrong for this GPU (gfx1031 / RX 6700 XT).
- `torch` is deliberately absent from `pyproject.toml` dependencies —
  install the ROCm/CUDA build manually first, or pip will silently swap
  in a CPU-only wheel.
- Primary `gutenberg.org` domain is unreachable from this machine;
  `gutenberg_client.py` falls back to `gutenberg.pglaf.org` / `aleph.pglaf.org`.

## Testing

`pytest tests/ -q` — 103 tests, all green.

## Journal navigation (`docs/project-journal.md`, ~2011 lines)

Don't read the whole file — `Read` with `offset`/`limit` around the
section you need. Numbering genuinely jumps `## 7` → `## 9` in the file
itself (confirmed, not a typo to "fix").

| § | Topic | Line |
|---|---|---:|
| 1 | What this project is | 11 |
| 2 | Architecture, in one pass | 23 |
| 3 | Meaningful decisions and why | 44 |
| 3.1 | Hold out a whole work per author | 46 |
| 3.2 | Word-level tokenizer, punctuation as tokens | 58 |
| 3.3 | Model: small Transformer encoder | 69 |
| 3.4 | Snapshot every best/interval/final | 80 |
| 3.5 | Torch is not a pyproject.toml dependency | 91 |
| 4 | Difficulties encountered | 101 |
| 4.1 | gutenberg.org unreachable | 103 |
| 4.2 | Retry strategy was slow | 120 |
| 4.3 | ROCm GPU "worked" but didn't | 142 |
| 4.4 | Output buffering hid progress | 175 |
| 4.5 | Two "preambles" data-quality problems | 191 |
| 4.6 | Two pinned IDs were audiobook catalog entries | 227 |
| 4.7 | Mirror TLS cert mismatch | 243 |
| 5 | Validation accuracy lied (key Phase-1 result) | 254 |
| 6 | Interview questions (Phase 1) | 296 |
| 7 | Phase 2: sufficiency + monitoring | 313 |
| 7.1 | Word-count audit | 323 |
| 7.2 | The Poe saga (3 fixes, in order of how wrong) | 334 |
| 7.3 | Two bugs found in the monitor itself | 386 |
| 9 | Phase 2b: val/dev/test methodology fix | 431 |
| 9.1 | The critique | 433 |
| 9.2 | The fix: real 3-way split, enforced by the tool | 450 |
| 9.3 | Repartitioning without breaking sufficiency | 473 |
| 9.4 | Retrained + evaluated once | 500 |
| 9.5 | Dev accuracy doesn't predict test accuracy (r=-0.198) | 509 |
| 11 | Phase 3: shortcut learning, capping, validation cycling | 565 |
| 11.1 | Shortcut diagnostic: distinctive vocab is mostly proper nouns | 575 |
| 11.2 | Excerpt capping: fix confounded by run-to-run noise | 632 |
| 11.3 | Validation cycling: which-book-held-out dominates for many authors | 658 |
| 11.4 | What this means for the headline number | 705 |
| 12 | Phase 4: classical stylometric baseline beats the Transformer | 718 |
| 12.1 | Design: reuse everything except the model | 730 |
| 12.2 | Result: baseline wins overall, fixes Kipling/Carroll specifically | 757 |
| 12.3 | What this changes about the project's story | 799 |
| 13 | Phase 5: Burrows' Delta + char n-grams -- the textbook method loses | 812 |
| 13.1 | What was built | 823 |
| 13.2 | Result: both Delta variants underperform logistic regression | 844 |
| 13.3 | Why the canonical method lost (excerpt-level scoring, no learned weights) | 859 |
| 13.4 | Per-author results, wildly method-dependent again (Lovecraft = stable) | 892 |
| 13.5 | What this changes about the project's story | 913 |
| 15 | Phase 6: CV extended to classical models | 931 |
| 15.1 | Delta is markedly more stable, not just less accurate | 945 |
| 15.2 | Update to the Stevenson framing (his dev accuracy is stable) | 988 |
| 17 | Phase 7: delexicalization of the neural model | 1007 |
| 17.1 | Why BERT was rejected instead of tried | 1009 |
| 17.2 | Design: reusing the shortcut diagnostic, not a POS pipeline | 1026 |
| 17.3 | Result: dev flat, test collapses 44.83%→10.31% | 1057 |
| 17.4 | What this changes about the project's story | 1117 |
| 19 | Phase 8: work-level (majority-vote) aggregated dev accuracy | 1147 |
| 19.1 | Design: dev-only, by necessity | 1164 |
| 19.2 | A real bug found and fixed before trusting the result | 1181 |
| 19.3 | Result: work-level accuracy substantially higher (41→60-67%) | 1207 |
| 19.4 | What this changes about the project's story | 1242 |
| 19.5 | Excerpt-level confusion matrix, both models | 1258 |
| 19.6 | Failure-cluster diagnostics: 1 confirmed pair, 1 "sink," volume ruled out | 1284 |
| 21 | Phase 9: CI/CD (GitHub Actions + Docker test-runner) | 1364 |
| 21.1 | Scoping Docker to CI only, not training | 1371 |
| 21.2 | What was built (Dockerfile, .dockerignore, ci.yml) | 1398 |
| 21.3 | Docker-group permission wrinkle, found and resolved | 1417 |
| 21.4 | What this changes about the project's story | 1434 |
| 22 | Phase 11: heuristic features on the logistic-regression baseline | 1446 |
| 22.1 | Design: seven features, computed from tokens already on hand | 1455 |
| 22.2 | Result: a real, modest, broadly-consistent improvement | 1480 |
| 22.3 | What this changes about the project's story | 1499 |
| 23 | Phase 12: targeted data augmentation for Bram Stoker | 1509 |
| 23.1 | What was added, and why | 1523 |
| 23.2 | Evaluation: CV, not a single retrain | 1550 |
| 23.3 | A file-naming inconsistency, found and folded in | 1600 |
| 23.4 | What this changes about the project's story | 1616 |
| 23.5 | Combining Phase 11+12: one recipe, not two ablations | 1631 |
| 23.6 | The one-time test evaluation: a real, confirmed gain | 1682 |
| 23.7 | Does the combined recipe's excerpt-level gain survive at the work level? | 1770 |
| 24 | Updated interview question map | 1816 |

## Working norms

- Only commit when explicitly asked.
- Update the journal as decisions/findings happen, not just at the end of a phase.
- Git identity is set locally for this repo (not globally) — it was unset when first needed.
- When data or methodology has a real limitation, disclose it in the config comments and journal rather than smoothing it over.
