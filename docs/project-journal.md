# Project Journal: Authorship Attribution MLOps Demo

Purpose of this document: a study aid for you, not project documentation.
It captures *why* things are the way they are, the problems that came up
mid-build, and the reasoning behind each nontrivial decision -- the stuff
an interviewer is likely to probe on that isn't visible just from reading
the code.

---

## 1. What this project is

A PyTorch text classifier that identifies which of 15 classical authors
wrote a short excerpt, built as a portfolio piece for an MLOps Engineer
role. The explicit goal: show that experimental ML code (a model that
works) is a small part of the job -- reproducibility, monitoring, and
operational rigor around it are the substance. This phase (Phase 1
"core") covers ingestion through training + snapshotting. Monitoring,
CI/CD, Docker, security hardening, and Terraform are later phases.

---

## 2. Architecture, in one pass

```
configs/authors.yaml      -- pinned (author, book_id, title, test_work) data
configs/training.yaml     -- seed, chunk size, model dims, epochs, etc.

src/authorship/ingest/    -- download (mirror fallback) + clean (strip PG boilerplate)
src/authorship/data/      -- tokenize, chunk into excerpts, work-level split, sha256 manifest
src/authorship/model/     -- small from-scratch Transformer encoder classifier
src/authorship/train/     -- device selection, seeding, training loop, snapshot capture
src/authorship/cli.py     -- authorship-ingest / authorship-train entry points

data/raw/, data/processed/ -- gitignored; regenerable from configs/authors.yaml
snapshots/<run>_epoch<N>_<reason>/ -- committed; weights + full provenance per milestone
```

Everything downstream depends on `configs/authors.yaml` being the single
source of truth for *what data exists*. Nothing else hardcodes a book ID.

---

## 3. Meaningful decisions and why

### 3.1 Hold out a whole *work* per author, not a random sample of excerpts

The obvious naive split is: chunk everything into excerpts, shuffle,
80/20 split. That measures "can the model recognize passages it's seen
variations of" -- not "can it recognize this author's *style*." Instead,
one full book per author (`test_work` in the config) never appears in
training at all. Val accuracy comes from held-out excerpts of the
*training* books (to track progress during training); test accuracy
comes only from the fully unseen book. This split design is the single
most important methodological decision in the project -- see section 5,
it's also what surfaced the most interesting result.

### 3.2 Word-level tokenizer that keeps punctuation as tokens

Authorship attribution research leans heavily on function words and
punctuation rhythm (comma density, dash usage, sentence-opener words) as
style fingerprints -- more so than the "content" words a normal NLP
tokenizer would keep and a stopword-filter would throw away. The
tokenizer (`data/dataset.py`) keeps common punctuation as standalone
tokens rather than stripping it, and does *not* do stopword removal.
Vocab is built only from training-work excerpts (never val/test) to avoid
leaking test vocabulary into the model's known-token set.

### 3.3 Model: small Transformer encoder, not char-CNN/LSTM

Originally scoped for CPU-only (no GPU detected in the primary
environment check), which would have argued for a cheaper architecture. Once
a working ROCm GPU path was found (see 4.2), a small Transformer became
affordable: embedding -> sinusoidal positional encoding -> 4 encoder
layers (8 heads, d_model=256) -> mean-pool over non-pad positions ->
linear classifier. Chose mean-pooling over a `[CLS]`-token approach for
simplicity (no need to prepend a token / manage its embedding
separately).

### 3.4 Snapshot every "best," a fixed interval, and the final epoch

The point of the whole project is a defensible training-progression
trail, not just a final checkpoint. A snapshot fires on: new best
validation accuracy, every N epochs regardless of best-ness (so there's a
trail even during a plateau), and always on the last epoch. Each snapshot
directory is self-contained: model weights, hyperparams, metrics
(including *per-author* accuracy), the exact data manifest (sha256 per
file), environment info (torch/python version, GPU name, git commit),
and an auto-generated `REPORT.md`.

### 3.5 Torch is not a `pyproject.toml` dependency

Deliberate. A generic `torch>=2.0` requirement would let `pip install -e .`
silently pull a CPU-only PyPI wheel over a carefully-installed
hardware-matched build (ROCm here, would be CUDA on other machines). Torch
is treated as a pre-installed, environment-specific thing you set up once,
outside of pip's resolver.

---

## 4. Difficulties encountered (the good interview material)

### 4.1 gutenberg.org is unreachable from this machine

Early environment check: `curl` to `www.gutenberg.org` timed out
completely, while `gutenberg.pglaf.org` (a mirror) and the `gutendex.com`
metadata API worked fine. This wasn't a code bug -- it's an environment
fact (likely the primary domain rate-limiting or blocking this IP range,
a known issue for Gutenberg and cloud/datacenter traffic). Design
response: the download client tries the primary site *and* mirrors, in
order, rather than hardcoding "use the mirror" -- because a portable
pipeline shouldn't assume every environment has the same network quirks
(e.g. a GitHub Actions runner would likely reach the primary fine).

**Interview angle:** this is a real example of "don't assume the
environment you're coding in is representative of every environment the
code will run in" -- and of verifying an assumption (network
reachability) empirically instead of guessing.

### 4.2 The retry strategy was originally very slow

First implementation retried *the same URL* 3 times (with backoff) before
trying the next candidate. Since the primary domain fails by timing out
(not a fast error), that meant burning ~45 seconds failing on primary
alone, *per filename pattern*, before ever reaching a mirror -- with 3
filename patterns tried, that's over 2 minutes wasted per book before
anything useful happened. A 2-author smoke test that should've taken ~15
seconds was still running after 3 minutes; killed it and looked at why.

Fix: reordered to sweep across *all* candidate URLs (primary + every
mirror) for one filename pattern before moving to the next pattern, with
a low per-request timeout (8s) and only 2 full sweeps total. Typical case
now: one fast timeout on primary, then success on the first working
mirror -- a handful of seconds per book instead of minutes.

**Interview angle:** retry logic has a shape, and the naive shape
(retry-then-fallback per candidate) has a very different worst case than
sweep-then-retry. Worth being able to explain the difference and why it
matters when one candidate is *always* going to fail (a dead retry budget
spent on a URL that will never succeed is pure waste).

### 4.3 The ROCm GPU "worked" but actually didn't

`torch.cuda.is_available()` returned `True` and named the GPU (AMD RX
6700 XT) correctly -- but the first real op (a matmul) crashed with `HIP
error: invalid device function`. Root cause: the GPU's architecture
(gfx1031 / Navi 22) isn't in the list of architectures ROCm ships
precompiled kernels for. A well-known community workaround is to set
`HSA_OVERRIDE_GFX_VERSION` to a *supported* nearby architecture (gfx1030,
i.e. `10.3.0`) so the runtime loads those kernels instead, which happen
to be close enough ISA-wise to run correctly on this hardware.

This got weirder: even after coding that override into `device.py` via
`os.environ.setdefault(...)`, training still crashed with the exact same
error. Turned out the user's own `~/.bashrc` already exported
`HSA_OVERRIDE_GFX_VERSION=10.3.1` -- which looks *very* plausible (it's
literally this GPU's real architecture number, gfx1031, spelled as a
version) but does not work, because telling HIP "the hardware is exactly
what it already is" provides no fallback at all. Since `setdefault` only
sets a value if one isn't already present, the ambient (wrong) value
silently won every time. Fix: changed it to a hard override
(`os.environ["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"`), with a comment
explaining exactly why a `setdefault` would be wrong here.

**Interview angle:** two separate lessons stacked on top of each other --
(1) "device detected" and "device works" are different claims, verify
the second one with an actual computation, not just an availability
check; (2) `setdefault`-style "only configure if unset" logic silently
inherits whatever is already in the ambient environment, which is exactly
wrong when you've *verified* a specific value is the one that works. Good
example of why "it looks reasonable" (10.3.1) isn't the same as "it's
verified" (10.3.0, confirmed via a real matmul benchmark: 0.44s on GPU vs
6.4s on CPU for the same op).

### 4.4 Output buffering hid training progress

The first full training run was launched in the background and appeared
to hang for ~20 minutes with zero output -- no epoch logs, nothing.
Turned out to be a red herring: Python fully buffers stdout when it's not
attached to a terminal (i.e. redirected to a file, as background tasks
are), so `print()` calls don't show up until the buffer fills or the
process exits. The run was actually progressing fine the whole time.
Fixed by adding `flush=True` to the training loop's print statements (and
running with `PYTHONUNBUFFERED=1`) so a long background run is actually
observable in real time instead of looking stuck.

**Interview angle:** "no output" and "no progress" are not the same
thing -- worth checking buffering behavior before assuming a hang,
especially for anything redirected/piped rather than run interactively.

### 4.5 Data quality: two "preambles" problems, exactly what was flagged upfront

The very first concern in scoping this project was "strip preambles,
glossaries, etc. that could damage data quality" -- and two concrete
instances of exactly that showed up during ingestion, not from anticipating
them in the abstract:

- **Jane Austen, Pride and Prejudice (Gutenberg ID 1342, the most commonly
  cited ID for this book):** this specific transcription is an annotated
  edition with a multi-thousand-word editorial preface by George
  Saintsbury (a different person entirely) plus a full "List of
  Illustrations" table of contents, all sitting between the
  machine-readable `*** START OF ... ***` marker and the actual first line
  of Austen's prose. The generic PG boilerplate stripper (which only knows
  about the standardized START/END markers) has no way to know that text
  *inside* those markers isn't actually the author's. Fixed by swapping to
  a different Gutenberg ID (42671) for the same book -- the plain 1813
  text without the added scholarly apparatus -- rather than trying to
  write a general-purpose "detect and strip a preface by someone else"
  heuristic, which would be fragile across 62 differently-formatted books
  from different eras and transcribers.
- **Several Poe short stories** had a stray plain-text credit line ("End
  of Project Gutenberg's *The Cask of Amontillado*, by Edgar Allan Poe")
  sitting just before the modern `*** END OF ... ***` marker -- a relic of
  older, pre-standardized PG transcriptions. This one *was* safe to
  generalize: added a regex that strips any line starting with "End of
  (the) Project Gutenberg" project-wide.

**Interview angle:** know the difference between a data-quality problem
worth a general rule (safe, low-risk, applies cleanly everywhere) and one
that's really "this specific source file is unusually messy" (better
solved by picking a cleaner source than by writing a heuristic that could
silently corrupt some *other* book's text). Also a nice concrete example
of why spot-checking actual output matters more than trusting that
"boilerplate stripped" == "clean data."

### 4.6 Two pinned book IDs were audiobook catalog entries, not text

`configs/authors.yaml` initially pinned IDs for Melville's *Typee* (23969)
and Charlotte Brontë's *Villette* (21181) that turned out to be Librivox
audiobook entries in Gutenberg's catalog -- the mirror only had `m4b/`,
`mp3/`, `ogg/`, `spx/` directories and a readme, no plain text at all.
Every filename pattern 404'd for a genuine reason (the file doesn't
exist), not a network problem. Found the correct alternate IDs (1900 and
9182 respectively) by querying the Gutendex API and checking which
candidate actually had a `text/plain` format pointing at a real body of
text rather than just a readme.

**Interview angle:** "the ID is wrong" and "the network request failed"
produce identical symptoms (404) but need different fixes -- worth
distinguishing rather than just retrying harder.

### 4.7 A mirror's TLS cert didn't match its own hostname

`aleph.gutenberg.org` consistently failed with `SSL: CERTIFICATE_VERIFY_FAILED:
Hostname mismatch`. Checked with `openssl s_client` directly: the
certificate served is actually issued for `aleph.pglaf.org` -- a genuine
server misconfiguration on Gutenberg's infrastructure, not a bug in this
project's code. Fixed by pointing at the hostname the certificate
actually matches.

---

## 5. The most interesting result: validation accuracy lied

First full training run (20 epochs, all 15 authors): validation accuracy
climbed steadily to ~95%. Held-out test accuracy (the truly unseen book
per author) peaked around epoch 8 at **~45%**, then flatlined/wobbled in
the 39-45% range for the remaining 12 epochs while val kept climbing.

Why: validation excerpts come from the *same books* as training (just
different excerpts, per the split design in 3.1) -- so the model can hit
90%+ val accuracy partly by learning book-specific vocabulary and topics
("Sherlock Holmes stories mention `deduction` and `Baker Street`") rather
than pure authorial style. The held-out-*work* test set is immune to that
shortcut, since the test book's specific vocabulary was never seen in
training at all -- and it exposed a real overfitting curve that a
naive train/val-only setup would have completely missed.

This is exactly the argument for the whole "hold out a full work"
design in the first place, and exactly the kind of signal a monitoring
layer (a later phase of this project) should be watching for and flagging
as a retraining trigger.

Per-author test accuracy at the best-test-accuracy snapshot (epoch 8)
also varied enormously, which is its own interesting story:

| Generalizes well | Generalizes poorly |
|---|---|
| Lewis Carroll (96%) | Edgar Allan Poe (0%) |
| Robert Louis Stevenson (94%) | Charlotte Brontë (2%) |
| Arthur Conan Doyle (91%) | Nathaniel Hawthorne (4%) |
| Mark Twain (84%) | Oscar Wilde (11%) |

Working hypothesis (not rigorously verified): authors with a very
consistent, idiosyncratic voice regardless of subject matter (Carroll's
wordplay, Stevenson's adventure-narrator cadence, Doyle's
Holmes-narration formula) transfer well to an unseen book. Poe's training
set is also unusually small (2 short stories, tens of thousands of words,
vs. full novels for most other authors) -- likely a data-quantity effect
compounding the style-consistency one. Worth digging into further once
the monitoring/explainability phase exists.

---

## 6. Likely interview questions this project sets you up for

- "Walk me through your train/val/test split and why it's not a simple
  random split." -> section 3.1 + 5.
- "Tell me about a time you found a bug that wasn't in your code." ->
  4.1 (network), 4.3 (ambient env var), 4.7 (mirror's own cert).
- "How do you make an ML pipeline reproducible?" -> section 3.4 (snapshot
  contents), plus data manifest hashing (`data/manifest.py`).
- "Tell me about a time a metric was misleading." -> section 5, directly.
- "How do you handle messy real-world data?" -> section 4.5, and
  specifically the judgment call between a general rule vs. picking a
  cleaner source.
- "How do you debug something that looks hung?" -> section 4.4.
- "How do you design retry/fallback logic?" -> section 4.2.

---

## 7. Phase 2: data sufficiency + monitoring

Prompted directly by section 5's finding and by a specific instinct: the
worst-generalizing authors (Poe, Charlotte Brontë, Hawthorne) might just
be data-starved, especially short-story writers like Poe. Goal: turn
that hunch into an enforced, reusable policy rather than a one-off fix,
then build the monitoring layer that was deferred out of Phase 1 --
reading snapshot history back and surfacing exactly the kind of insight
that motivated building it.

### 7.1 The word-count audit confirmed the hunch, sharply

A quick script (word count per author's non-test works) found Poe at
**~9,400 training words** -- roughly 10x less than the next-smallest
author (Lovecraft, ~86,000). Formalized this as a real gate rather than
eyeballing it: `min_train_words: 75000` in `configs/authors.yaml`,
enforced by a new `authorship-ingest` step
(`src/authorship/data/sufficiency.py`) that fails the whole ingestion run
if any author falls short -- the same "fail loudly, don't silently ship
bad data" instinct as the boilerplate-marker check in Phase 1.

### 7.2 The Poe saga: three fixes, in order of how wrong they turned out to be

This is the richest material from this phase -- a real multi-step
debugging story, not a single clean fix.

**Attempt 1: pad Poe with his only novel.** Added *The Narrative of
Arthur Gordon Pym of Nantucket* (~71,000 words) to clear the floor.
Retrained. Held-out test accuracy: **still 0%.** Diagnosed rather than
shrugged off -- loaded the actual snapshot and ran inference on Poe's 9
test excerpts directly: predictions scattered across 4 different authors
with no dominant confusion, and Poe's own *validation* accuracy (drawn
mostly from Pym now) didn't improve either (75% vs. 80% before, despite
8.5x more data). Conclusion: Pym is a long adventure/travel narrative,
stylistically distant from the atmospheric Gothic tales the held-out test
story represents -- padding word count with material in a different
register diluted the style signal instead of reinforcing it. Word count
was necessary but nowhere near sufficient.

**Attempt 2: replace Poe with Ray Bradbury.** Checked Gutendex before
touching any config this time (learned that much from attempt 1). Found
16 results; had to filter out 3 self-published fanzine issues (his own
editorial text admitted they included "various authors and fans" --
exactly the mixed-authorship risk to watch for) and 1 story co-authored
with Leigh Brackett. What was left -- 12 legitimately solo Bradbury
stories -- totaled only 71,278 words, and all of it is pre-fame 1938-42
pulp sci-fi (everything from his famous period, *Martian Chronicles*
onward, is still under US copyright until the 2040s-50s). Short of the
floor even using every story for training with none held out. Dead end,
caught before pulling any data.

**Attempt 3: replace with Victor Hugo, caught before checking data at
all.** Wrong for a completely different reason: Hugo wrote in French, so
every English text on Gutenberg is a translation. An authorship
classifier trained on translated text partly learns the *translator's*
voice, not the author's -- a category error for this project's whole
premise, independent of word count or copyright.

**What worked: Rudyard Kipling.** English-original, sole-authored, huge
clean public-domain catalog. Picked 4 novel/collection-length works
(*Kim*, *The Jungle Book*, *The Second Jungle Book*, *Puck of Pook's
Hill*), held out *The Second Jungle Book* as the test work. Result: **71%
held-out test accuracy** -- solidly mid-pack, nothing like Poe's 0%.

**Interview angle:** this is a genuinely good "how do you debug a model
problem" story precisely because the first fix looked reasonable and
failed anyway -- the lesson isn't "add more data," it's "more data in a
*different register* doesn't just fail to help, it can dilute a signal
that was already forming." It's also a clean demonstration of checking
disqualifying constraints (copyright status, translation, co-authorship)
*before* writing any config, after attempt 1 taught the cost of not
doing that.

### 7.3 Building the monitor surfaced two bugs in the monitor itself

`src/authorship/monitor/report.py` reads snapshot history back and
reports: per-run accuracy tables, a per-author word-count-vs-accuracy
join, and an automated overfitting/retraining-trigger detector. Building
it immediately surfaced two bugs worth remembering:

**Bug 1: the overfitting detector didn't detect the overfitting from
section 5.** First version flagged a run only if validation accuracy kept
*climbing* by some margin after test accuracy peaked. Ran it against
`full_run` (the exact run that motivated building this): no flag. Why:
val was already at 93% by the epoch test accuracy peaked (epoch 8), and
only rose to 94.76% by epoch 20 -- a 1.76-point climb, under the
threshold, even though the model was clearly still overfitting. The
actual signature isn't "val climbs a lot more" -- it's the *val-minus-test
gap widening* (48.34% at the peak vs. 53.14% at the final epoch, a real
4.8-point widening). Rewrote the detector around gap-widening instead of
raw val movement; it now correctly flags `full_run` and correctly stays
quiet on `full_run_v3` (where test accuracy was still improving at the
final epoch -- nothing to have diverged from yet).

**Bug 2: "latest run" picked the wrong run.** The per-author comparison
chart is supposed to show the most recent training run. First version
picked it by "most epochs" -- but every run uses the same 20-epoch
config, so all three runs tied, and `max()` silently returned the first
one in iteration order (`full_run`, the oldest, still-has-Poe run) rather
than the actually-latest one. Fixed by using the snapshot files' mtime
instead of epoch count -- recency has to come from when something was
actually written, not from a value that's constant across every run by
construction. Caught by actually looking at the generated chart rather
than trusting the code because the tests passed.

**Interview angle:** both bugs share a root cause -- a metric or
tie-breaker that's technically defined but doesn't measure the thing it's
named for. "Did val accuracy increase" isn't "did the model overfit."
"Which run has the most epochs" isn't "which run is newest." Worth
checking that a metric's *edge cases* (val already high before the
window starts; every run tying on the tie-breaker) don't silently defeat
its stated purpose -- and worth actually eyeballing generated
artifacts (a chart, a report) rather than trusting green tests alone,
since the tests were written against the same flawed mental model as the
code.

---

## 9. Phase 2b: the val/dev/test methodology fix

### 9.1 The critique

After Phase 2 shipped, a colleague reviewing the journal flagged
something sharper than a naming nitpick: "test" in this project doesn't
mean what "test set" conventionally means. By ML convention, a test set
earns its unbiased status by being touched *exactly once*, after every
architecture/hyperparameter/threshold/dataset decision is already
frozen. What this project called `test_work` was a genuinely held-out
*document* (correct), but it was evaluated at every snapshot throughout
training and repeatedly used to make decisions: diagnosing why Poe
scored 0%, deciding to swap him for Kipling, and tuning the overfitting
detector's `min_gap_widening` threshold by looking directly at computed
values from those same runs. Held-out content + repeated inspection +
decisions made in response to it = a dev set, not a test set, regardless
of what the code called it. Every number reported as "test accuracy" in
sections 5 and 7 was, honestly, a dev-set number.

### 9.2 The fix: a real three-way split, enforced by the tool itself

Introduced a second held-out role per author in `configs/authors.yaml`:
`dev_work` (the old `test_work`, renamed -- inspected repeatedly during
development, exactly as before) and a new `test_work` (held out from
training *and* from all development-time evaluation). The training loop
(`train/loop.py`) now discards the test split the moment `build_excerpts`
returns it -- it's structurally never loaded into a DataLoader there, so
training code has no path to touch it even by accident.

The only code allowed to see test data is a new module,
`src/authorship/eval/final_eval.py`, run via `authorship-final-eval`.
It reconstructs the exact training-time vocab (same config, same seed,
deterministic), loads a frozen snapshot's weights, and evaluates once.
The tool enforces the "look once" discipline itself rather than trusting
memory: it refuses to overwrite an existing `FINAL_TEST_REPORT.md`
unless `--force` is passed, with a message explaining that re-running
after seeing a result is exactly the kind of repeated peeking that
compromises a test set's validity. Before running it, the snapshot
selection rule was declared up front, before looking at anything: always
the final epoch, no cherry-picking a "better-looking" earlier
checkpoint.

### 9.3 Repartitioning the corpus without breaking the sufficiency gate

Freeing up a second held-out work per author meant re-checking
`min_train_words` against a now-smaller training pool for all 15
authors. Most could simply have one existing training work reassigned to
`test_work` with room to spare. Two couldn't:

- **Lewis Carroll**: non-dev pool is only 96,574 words total; holding out
  *any* second work still left too little to train on except one -- *The
  Hunting of the Snark* (~5,200 words, a narrative poem). Only that
  option cleared the floor, which means Carroll's test set is now tiny
  (a handful of excerpts) -- a real, disclosed limitation, not a hidden one.
- **H.P. Lovecraft**: non-dev pool is 86,088 words; even holding out the
  *smallest* of the four remaining stories left training 862 words short
  of the floor. Needed a genuinely new work. Added *The Case of Charles
  Dexter Ward* (44,881 words, sole-authored, verified clean) rather than
  lower the bar.
- **Mary Shelley** stayed at 3 works: a candidate 4th
  ("Tales and Stories: Now First Collected", id 56665) was rejected after
  inspection -- it carries a multi-thousand-word critical introduction by
  Richard Garnett, the identical non-authorial-preface contamination risk
  as the original Austen/Saintsbury problem from Phase 1, with no plainer
  edition available. Accepted a disclosed limitation instead: Shelley now
  trains on a single document (*The Last Man*, 174,621 words -- still
  comfortably over the floor, just with no second training document to
  average style over).

### 9.4 Retrained, then evaluated once: the numbers roughly held up

Retrained fresh (`full_run_v4`) with test data completely unseen during
training. Final epoch dev accuracy: 41.77% -- in the same range as the
Phase 2 numbers. Then ran `authorship-final-eval` exactly once: **44.83%
true test accuracy.** Close to the dev-based estimate, which is
reassuring at the aggregate level -- but the per-author breakdown tells
a completely different story (next section).

### 9.5 The real finding: per-author dev accuracy doesn't predict per-author test accuracy

Lined up per-author dev accuracy (repeatedly-inspected, from training)
against per-author test accuracy (the one-time blind number) for the
same model:

| Author | Dev acc | Test acc | Delta |
|---|---:|---:|---:|
| Lewis Carroll | 96.75% | 9.52% | -87.2pp |
| Robert Louis Stevenson | 78.40% | 12.59% | -65.8pp |
| Rudyard Kipling | 66.93% | 2.94% | -64.0pp |
| Charlotte Brontë | 2.82% | 67.13% | +64.3pp |
| Nathaniel Hawthorne | 16.40% | 75.47% | +59.1pp |
| Mark Twain | 59.53% | 22.15% | -37.4pp |

(full table in `reports/latest/index.md`). The **Pearson correlation
across all 15 authors is -0.198** -- essentially zero, if anything
slightly negative. Carroll looked like the model's best generalizer on
dev and is nearly its worst on test. Hawthorne and Charlotte Brontë
looked like near-total failures on dev and are among the best performers
on test. This is close to a complete rank inversion, not just noise
around a real signal.

Why: this project holds out exactly *one* document per author for dev
and a *different* one for test. Per-author accuracy is then really
measuring "how well does this specific held-out book match the training
books' style/vocabulary" -- a property of *which document got picked*,
not a stable property of "how consistent is this author's voice."
Carroll's dev work (*Through the Looking-Glass*) apparently resembles
his training works closely; his test work (a 5,200-word nonsense poem,
already flagged in 9.3 as a thin, atypical sample) does not, and
vanishingly few excerpts means the number is doubly noisy. Some of the
inversions have a legible cause like that; others (Kipling's collapse,
Stevenson's collapse) don't have an obvious one from inspection alone --
which is itself the point: single-document per-author evaluation has
enough variance that "this author generalizes well" conclusions drawn in
Phase 2 (e.g. "Kipling works great, 71% dev accuracy!") were substantially
an artifact of which one book got held out, not a measured property of
the author's style consistency. The aggregate number (44.83%) is stable
because averaging over 15 authors' worth of excerpts washes out
individual noisy documents -- but it was never safe to read the
per-author breakdown as author-level ground truth, and Phase 2's
narrative around which authors "generalize well" should be read with
that in mind.

**This wasn't available to notice before this fix.** With only a dev set
being inspected, there was no second, independent held-out document per
author to compare against -- the inversion is only visible because a true
test set now exists. Natural next step, not done here (real scope
expansion, not a quick follow-up): rotate which work is held out per
author across multiple training runs (a per-author cross-validation),
and report a per-author accuracy *distribution* instead of a single
number, before trusting any individual author's generalization story.

---

## 10. Updated interview question map

- "Walk me through your train/val/test split and why it's not a simple
  random split." -> section 3.1 + 5 + 9 (the split evolved twice).
- "Tell me about a time you found a bug that wasn't in your code." ->
  4.1 (network), 4.3 (ambient env var), 4.7 (mirror's own cert).
- "How do you make an ML pipeline reproducible?" -> section 3.4 (snapshot
  contents), plus data manifest hashing (`data/manifest.py`).
- "Tell me about a time a metric was misleading." -> section 5, 7.3's
  first bug, and 9.5 (a whole additional layer of the same lesson).
- "How do you handle messy real-world data?" -> section 4.5, and the
  judgment call between a general rule vs. picking a cleaner source.
- "How do you debug something that looks hung?" -> section 4.4.
- "How do you design retry/fallback logic?" -> section 4.2.
- "Tell me about a fix that didn't work, and what you did next." ->
  section 7.2, directly -- three attempts, two dead ends caught by
  checking constraints before pulling data, one that worked.
- "How do you validate data before it reaches training?" -> section 7.1,
  the enforced word-count gate.
- "Tell me about a bug in your own monitoring/observability code." ->
  section 7.3 -- both bugs, and why passing tests didn't catch them
  (the tests encoded the same wrong assumption as the code).
- "What's the difference between a dev set and a test set, really?" ->
  section 9.1-9.2, with a concrete example of the difference mattering,
  not just the textbook definition.
- "How do you enforce a process discipline (like 'evaluate this once')
  in code rather than trusting people to remember?" -> section 9.2, the
  `authorship-final-eval` re-run guard.
- "Tell me about a time you were wrong about a model's behavior." ->
  section 9.5 -- Phase 2's "Kipling generalizes great" conclusion, which
  a true test set mostly refuted.
- "How much do you trust a single held-out evaluation?" -> section 9.5,
  directly -- a Pearson correlation of -0.198 between two different
  held-out documents for the same authors is a concrete, quantified
  answer to "not much, at the per-author level, with n=1 document."
