# Architecture decisions: the competing models, one level up

The journal (`docs/project-journal.md`) records decisions as they happened,
in order, with full detail. This document is the opposite view: a snapshot
of where the project ended up, why four competing modeling approaches
exist side by side instead of one winner (plus a fifth, diagnostic-only
variant), and what's still open. Read this when you've lost the thread of
*why* things are the shape they are; go to the journal (line numbers
below) when you need the detail behind a claim.

## The core methodology, unchanged since Phase 2b

Every model described below is trained and scored through the same
harness: a `dev_work` (repeatedly inspected, used to make decisions) vs.
`test_work` (touched exactly once, per author) split, enforced
structurally — the training loop never loads test data, and the one tool
that does refuses to overwrite its own report. This is the one piece of
the project that every other decision sits on top of. See CLAUDE.md's "one
concept to never re-derive" section and journal §9 if you need the
history of why (the earlier val/dev/test conflation produced misleading
validation accuracy — journal §5).

Everything that follows is downstream of that harness, not a replacement
for it.

## The four competing models

Every number below is **excerpt-level** (scored on isolated 300-token
fragments, one guess per fragment) — see the work-level section further
down before treating these as a hard ceiling.

| Model | What it is | Test accuracy | Avg. per-author std (5 CV folds) |
|---|---|---:|---:|
| Neural Transformer | Small encoder, learned embeddings, mean-pool + linear head | 44.83% | 14.2pp |
| Logistic regression | Function-word relative frequencies → `StandardScaler` + `LogisticRegression` | **53.20%** (best avg) | 12.7pp |
| Burrows' Delta (function words) | Z-scored nearest-author-profile distance, no learned weights | 28.90% | **7.5pp** (most stable) |
| Burrows' Delta (character n-grams) | Same Delta classifier, char 4-gram features instead of function words | 33.52% | 8.5pp |

None of these dominates the others on both axes. That's the headline
finding of the whole project, not a hedge: **there is a real
accuracy/stability tradeoff, not a single winner.** A fifth variant —
delexicalizing the neural model — exists too, but it's a diagnostic, not
a sixth entry in this tradeoff; see below.

### Why the neural model exists and what it's for

The Transformer was the original architecture (journal §3.3) — a portfolio
piece demonstrating you can build, train, snapshot, and monitor a small
PyTorch model correctly. It's the highest-capacity model here and the one
most prone to shortcut learning: an early diagnostic (§11.1) showed its
distinctive per-author vocabulary was mostly proper nouns (character
names, place names) rather than transferable style, meaning some of its
accuracy is name-matching in disguise. Capping and validation cycling
(§11.2, §11.3) were built specifically to interrogate this. It is not the
best performer on any axis anymore, but it's the reason the sufficiency
gate, monitoring, snapshotting, and CV infrastructure exist at all — the
other three models were bolted onto that infrastructure, not built from
scratch.

### Why logistic regression wins on average but isn't a clean victory

Function-word frequency + logistic regression was Phase 4's answer to "is
44.83% actually close to what's achievable on this corpus" (journal §12).
It beat the neural model overall and fixed two authors specifically —
Kipling (+59.2pp) and Carroll (+57.1pp) — where the neural model's
shortcut-prone capacity was actively hurting it on short/idiosyncratic
works. But Phase 6's CV extension (§15) showed its per-author accuracy
swings almost as much as the neural model's does (12.7pp vs 14.2pp avg
std) depending which book is held out. The reason: it's still a learned
classifier with weights free to concentrate on a book-specific
correlation, just in function-word space instead of vocabulary space.
Higher average accuracy is not the same claim as "more honest" or "more
stable" — those are separate axes, and this project measures both instead
of reporting only the one that flatters.

### Why Burrows' Delta underperforms despite being the textbook method

Delta is the classical stylometry answer, structurally incapable of
learning a book-specific shortcut — it has no trained weights, just a
z-scored distance to each author's mean profile (journal §13). It scored
lowest of the four (28.90%/33.52%), and §13.3 traces this to two causes
specific to how it was adapted here, not a general indictment of the
method: it was scored at excerpt level (~300 tokens) rather than its
native whole-document granularity, and its z-score statistics are
calibrated across only ~15 author profiles, which is a small sample for
that step. Phase 6's CV run (§15.1) is what turned "lower accuracy" into
"lower accuracy, but roughly twice as stable" — 7.5-8.5pp avg std vs.
12.7-14.2pp for the two learned models. That stability is Delta's genuine
advantage: it can't overfit to which book you happened to hold out,
because it has nothing to overfit *with*.

### The fifth variant: delexicalizing the neural model (a diagnostic, not a competitor)

After the four-model tradeoff above was established, the next question
was whether a bigger, pretrained encoder (BERT-style) could push
accuracy higher. It was rejected before being tried: a larger pretrained
LM is *better*, not worse, at latching onto the proper nouns and
recurring names §11.1 already flagged as a shortcut, so swapping it in
was assessed as likely to inflate accuracy via the same shortcut rather
than fix it (journal §17.1).

Instead, the neural model was retrained with its diagnosed shortcut
vocabulary (2,996 tokens — the union of every author's top-200
distinctive training words, reusing the existing `vocab_overlap`
diagnostic rather than adding a POS-tagging dependency) masked out
uniformly across train/dev/test. The result was decisive and not what a
"cleaner baseline" framing would predict: dev accuracy was unchanged
(41.77% → 41.73%), but test accuracy collapsed from 44.83% to **10.31%**
— barely above the 6.67% random baseline (journal §17.3). Per-author,
every author who scored above ~30% originally dropped 26-71 percentage
points; every author who scored below ~25% originally stayed flat or
improved slightly. This was checked for a reconstruction bug (vocab and
excerpt-count parity confirmed identical across independent rebuilds)
before being trusted as a real result.

This is the sharpest confirmation yet that a large share of the original
neural model's test accuracy was shortcut-driven, not stylistic — a
causal result, not just the earlier correlational evidence. But it also
means this delexicalized model is not a usable baseline: at 10.31% it's
the worst of all five, and its value is diagnostic. The rule-based
heuristic-feature layer planned next (sentence length, punctuation
ratios, etc.) is being layered onto the logistic-regression baseline
instead, tracked as an independent, separately-measured experiment
(journal §17.4).

### Every number above understates real performance: excerpt-level vs. work-level

All the numbers in this document, and every one-time test accuracy this
project has reported, score isolated 300-token excerpts independently.
Real authorship attribution is a whole-document judgment. Phase 8
(journal §19) tested this directly: majority-voting predictions across
all excerpts from the same held-out `dev_work` (dev-only — raw
per-excerpt test predictions were never saved, so this can't be checked
against `test_work` without violating the one-time-eval rule):

| Model | Excerpt-level dev accuracy | Work-level (majority-vote) dev accuracy |
|---|---:|---:|
| Logistic regression (function words) | 41.42% | **66.67%** |
| Neural Transformer | 41.77% | **60.00%** |
| Logistic regression (heuristics + Stoker aug, journal §23.7) | 44.79% | 66.67% (unchanged) |

Both models recover a large amount of accuracy once scored at the unit
the task is actually asked at (+25.25pp and +18.23pp respectively). This
directly answered the question that motivated the check: the excerpt-level
headline numbers were not a hard ceiling the way they looked, so more
feature engineering isn't racing a wall that's actually much higher up.
It's not a story of "it was 90%+ all along" either — 5-6 of 15 authors
are still wrong even after aggregation, with only 15 works this metric
moves in ~6.67pp increments (a coarse estimate, same caveat as the CV
work in §11.3). The informative part is *which* works are still wrong:
Herman Melville's dev work is misclassified as Nathaniel Hawthorne under
*both* architecturally-unrelated models, and Hawthorne's is misclassified
as Melville, both ways — a mutual, symmetric confusion, plus Brontë
misclassified as Austen under both. Two very different models agreeing
on the same specific error, after excerpt-level noise has already been
averaged out, is strong evidence of genuine document-level stylistic
overlap between those pairs specifically, not something more features or
a different architecture is likely to fix.

The third row (journal §23.7) is a useful negative result: the combined
heuristics + Stoker-augmentation recipe raised excerpt-level dev accuracy
by 3.37pp over the original logistic-regression baseline, but all 15
held-out works still get the identical majority-vote prediction as
before — same 10 right, same 5 wrong, same wrong author each time. A
real excerpt-level gain doesn't automatically mean the whole-document
judgment changed; with only 15 works, a swing this small was never going
to flip a vote.

One methodological note worth carrying forward: building this check
surfaced a real bug in the check itself, not the models — reconstructing
an older snapshot (`full_run_v4`) against the *current* shared
`configs/training.yaml` silently mismatched, because that file had been
edited in place (capping added) after that snapshot was trained. Fixed
by reconstructing from the snapshot's own `hparams.json` instead
(journal §19.2) — worth remembering any time an old snapshot needs to be
reloaded against a config file that keeps getting edited for newer work.

## What this means, per author

Three findings cut across models:

- **H.P. Lovecraft scores well under every method** (67-98% depending on
  model, journal §13.4) — the one author whose style signal is strong and
  consistent regardless of architecture. Useful as a sanity check: the
  corpus and pipeline can produce a real, robust signal when the author's
  style is distinctive enough.
- **Robert Louis Stevenson's single-book test score (15.83%) looked like
  a universal failure** across all four models before Phase 6. CV
  revealed this was largely an artifact of one unusually hard held-out
  book: under logistic regression, his dev accuracy across 5 different
  rotated held-out books ranges 50.6%-69.4% (mean 62.5%, std 6.8pp) —
  moderate and fairly stable, not a true weak point (journal §15.2). This
  is the clearest demonstration in the project of why a single train/test
  draw can misrepresent an author's real difficulty, and why the CV
  infrastructure was worth building.
- **Melville and Hawthorne are genuinely, mutually confusable — and
  Charlotte Brontë isn't genuinely confusable with anyone, she's a
  "sink."** A confusion-matrix critique proposed a genre/register
  confound explaining a five-author failure cluster (journal §19.5).
  Four follow-up checks (§19.6) confirmed it for exactly one pair:
  Melville↔Hawthorne, verified three independent ways (classifier
  confusion, an unweighted Delta-distance nearest-neighbor check, and a
  near-symmetric confusion-asymmetry ratio), replicated across both
  architectures. Brontë — the biggest single driver of the depressed
  aggregate, with more dev excerpts than any other author — does *not*
  hold up the same way: her nearest neighbor in raw Delta feature space
  is Dickens, not Austen, and her big confusions are all strongly
  one-directional (asymmetry ratio 0.90-1.00), meaning her hard-to-classify
  excerpts default to a common "sink" class rather than genuinely
  resembling any one author. Training-data volume was checked and ruled
  out as a competing explanation (r≈-0.17, n=15 — no meaningful
  correlation).

## Paths forward (in rough priority order)

1. ~~**Rule-based heuristic features on top of logistic regression.**~~
   **Done (journal §22).** Seven sentence-length/lexical-diversity/
   punctuation-rate features, added alongside the function-word vector
   and measured as an independent ablation. Real but modest: micro dev
   accuracy 41.42% → 44.44% (+3.02pp), confirmed via 5-fold CV
   (unweighted mean of per-author rotated means 52.19% → 53.71%, 13 of
   15 authors improved). Later spent on a one-time final-eval as part of
   the combined recipe below, not in isolation — see item 2's follow-up.
2. ~~**Targeted data augmentation for a genuinely weak author.**~~
   **Done (journal §23).** Bram Stoker was the target — consistently
   weakest-or-near-weakest across all four model families' CV tables,
   unlike Stevenson (whose weakness was already shown to be a
   single-draw artifact, §15.2) or Melville (already explained as
   genuine stylistic overlap, §19.6). Added *The Snake's Pass* (PG
   #68966) as additional training text. Result is model-dependent, not
   uniform: logistic regression improved substantially (32.6% → 44.0%,
   +11.4pp CV), both Delta variants were essentially unmoved (no learned
   weights to give a book-specific decision boundary more room to fit),
   and the neural model showed a small decline on the three
   directly-comparable folds (18.9% → 16.2%). More training text helped
   the model most able to exploit it, not authorship attribution on this
   author uniformly. **Follow-up (journal §23.5):** combined with item 1
   above into one retrain — logistic regression + heuristic features on
   the corpus including *The Snake's Pass* — giving 54.17%, the best of
   the four conditions tested. The combined gain over heuristics-alone is
   concentrated almost entirely in Stoker himself (37.3% → 50.3%), not a
   roster-wide lift; nearly every other author is flat or a hair lower
   under the combined recipe than under heuristics alone. **Final-eval'd
   once, by explicit request (journal §23.6): 56.12% test accuracy — a
   real, confirmed +2.92pp over the original 53.20% baseline, the
   project's new best.** Stoker's real test-book accuracy moved even
   more than CV projected (64.53% → 77.03%, +12.5pp); H.G. Wells moved
   even further (48.80% → 61.60%, +12.8pp) despite not being the
   augmentation's target, attributable to the heuristic-features lever
   alone; Lewis Carroll dropped sharply (66.67% → 42.86%), most likely
   amplified by his already-disclosed tiny test set (§9.3) rather than a
   genuine regression. Not folded into the five-model table in
   CLAUDE.md's Current State, since both the feature set and the corpus
   changed relative to `baseline_v1` — reported as a distinct entry.
3. ~~**Docker/CI-CD.**~~ **Done (journal §21).** A CI-only, CPU-only
   `Dockerfile` + `.github/workflows/ci.yml` (GitHub Actions) build the
   image and run the full suite on push/PR. Deliberately scoped to CI,
   not a training environment — `train/device.py`'s ROCm workaround is
   specific to this machine's GPU, so a "portable training container"
   wouldn't actually be portable (§21.1). Locally verified: image builds,
   all 84 tests pass inside it in ~3s. Not yet exercised by a real GitHub
   Actions run — no git remote is configured for this repo yet.
4. ~~**Committing Phases 3-9.**~~ **Done.** All of Phases 3-10 (shortcut
   diagnostics, capping, CV, baseline, Delta, CV-for-classical,
   delexicalization, work-level aggregation, failure-cluster diagnostics,
   CI/CD) are committed as of commit `b25d846`.
5. **Not recommended: chasing accuracy for its own sake, or a bigger
   pretrained model.** The project's stated point is honest methodology
   over squeezed accuracy (CLAUDE.md, "What this is"). Phase 7 is the
   worked example of why: BERT was rejected up front as likely to
   amplify a known shortcut rather than fix it (§17.1), and even the
   targeted, well-motivated delexicalization experiment that was tried
   instead produced a worse model, not a better one — its value was in
   what it revealed, not in what it scored. Phase 12's data-augmentation
   result reinforces the same point from a different angle: even a
   well-motivated, well-targeted intervention doesn't move every model
   the same way, and reporting the split result honestly is more useful
   than picking the one number that looks like a win. Further experiments
   should be judged by what they'd teach, not by whether they might beat
   53.20%.

## Where to look for more

- Full decision log, in order: `docs/project-journal.md` (section index
  in CLAUDE.md).
- Raw CV numbers behind the stability claims:
  `reports/cv_summary_neural.md`, `reports/cv_summary_baseline.md`,
  `reports/cv_summary_delta_function_words.md`,
  `reports/cv_summary_delta_char_ngrams.md`. (The neural report was
  saved under the legacy bare name `cv_summary.md` before other model
  types existed; retired in favor of the consistent `_neural` suffix in
  Phase 12 — §23.3.)
- Shortcut-learning evidence: `reports/shortcut_diagnostic.md`.
- Delexicalization result, including the full per-author before/after
  table: `final_evaluation/delex_v1/FINAL_TEST_REPORT.md` and journal
  §17.3.
- Work-level (majority-vote) comparison, including the full per-work
  detail for both models: `reports/work_level_eval.md` and journal §19.3.
  The same check re-run on the combined recipe (unchanged at 66.67%):
  `reports/work_level_combined_recipe.md` and journal §23.7.
- Full excerpt-level confusion matrices for both models (which specific
  authors get confused for which): `reports/confusion_matrix.md` and
  journal §19.5.
- Failure-cluster diagnostics (macro-average, training-volume
  correlation, Delta distances, confusion asymmetry): `reports/failure_cluster.md`
  and journal §19.6.
- CI/CD: `Dockerfile`, `.dockerignore`, `.github/workflows/ci.yml` (repo
  root) and journal §21.
- Heuristic-features ablation (dev + CV results): `baseline_runs/baseline_heuristics_v1/`,
  `reports/heuristic_experiment/cv_summary_baseline.md`, and journal §22.
- Bram Stoker data-augmentation experiment (before/after CV, all four
  models): `configs/authors.yaml` (Stoker's `works` entry notes why),
  the current `reports/cv_summary_*.md` files, and journal §23.
- Combined heuristics + augmentation recipe (the current best-performing
  logistic-regression config, dev/CV validation): `baseline_runs/baseline_heuristics_stoker_aug_v1/`,
  `reports/heuristic_stoker_combined/cv_summary_baseline.md`, and
  journal §23.5.
- The combined recipe's one-time test result (56.12%, the project's
  current best): `final_evaluation/baseline_heuristics_stoker_aug_v1/FINAL_TEST_REPORT.md`
  and journal §23.6.
- One-time, non-reproducible test numbers: the table in CLAUDE.md's
  "Current state" section is the canonical copy — don't re-run
  `authorship-*-final-eval` to check them.
