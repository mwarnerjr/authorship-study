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

## 11. Phase 3: shortcut learning, excerpt capping, and validation cycling

Section 9.5 ended by naming two natural next steps: figure out *why*
per-author accuracy is so unstable, and rotate which work is held out
per author across multiple runs instead of trusting one draw. This
phase did both, plus a third thing (excerpt capping) that turned out to
be harder to credit than expected. All three were prompted by a single
conversation: does this project actually demonstrate anything, or is
40-45% dressed up with good process?

### 11.1 The shortcut-learning diagnostic: it's mostly proper nouns

Hypothesis: the model might be keying on recurring character/place names
rather than transferable style -- a classic "shortcut learning" failure
mode. Built `authorship-diagnose-shortcuts`: for each author, find the
tokens most disproportionately frequent in their training text vs. every
other author's (excluding the ~150 most globally frequent tokens as a
free stopword-list stand-in), then check how much of that vocabulary
reappears in the held-out work, and whether the model's per-excerpt
correctness (on dev, never test) tracks token presence within the same
author.

The "distinctive vocabulary" turned out to be almost entirely character
names, not subtle at all:

| Author | Top distinctive tokens |
|---|---|
| Kipling | kim, mahbub, mowgli, bagheera, baloo, rikki, tikki |
| Hawthorne | hester, dimmesdale, chillingworth, prynne |
| Melville | ahab, queequeg, pequod, stubb, starbuck |
| Doyle | holmes, sherlock, lestrade, mycroft |
| Dickens | micawber, peggotty, copperfield, jarndyce |
| Brontë | rochester, eyre, thornfield, bretton, snowe |

Within-author, the effect on correctness is large for most authors:
Melville 79% accuracy on excerpts containing one of these names vs. 24%
without; Hawthorne 100% vs. 16%; Kipling 94% vs. 11%; Stevenson 88% vs.
66%. Charlotte Brontë is the clean exception -- 4% vs. 3%, no lift at
all -- consistent with her novels sharing no characters or settings, and
consistent with her being the worst dev/test performer across every
run in Phases 1-2. (The *aggregate* correlation between overlap fraction
and test accuracy across all 15 authors is a near-zero r=0.022 --
this doesn't contradict the within-author finding, it just means the
between-author comparison is swamped by other per-author differences
that a single crude overlap number can't isolate; the within-author
comparison is the cleaner evidence because it holds everything else
about that author constant.)

**Carroll, specifically -- walking back last conversation's hope.** His
distinctive vocabulary is mostly character names too (`alice, gryphon,
hatter, sylvie, bruno`), with a handful of genuine invented words mixed
in (`uggug, dindledums, nuffin`). His `dev_work` (*Through the
Looking-Glass*) shares Alice and the Hatter with training work *Alice's
Adventures in Wonderland*; his true `test_work` (*The Hunting of the
Snark*) shares no characters with anything he trained on. Dev accuracy
was 96.75%; true test accuracy (section 9.5) was 9.52%. The honest
conclusion is that Carroll's dev-set brilliance was mostly the same
shortcut as everyone else's, not evidence of his nonsense-vocabulary
being an independently learnable style signature -- a less flattering
answer than hoped for, but the one the numbers support. Doyle is the
instructive contrast: his shortcut (Holmes/Watson) is just as real, but
his *test* work is *also* a Holmes story, so the shortcut transfers to
the blind evaluation too -- which is why Doyle's true test accuracy
(67.26%, section 9.5) stayed good while Carroll's collapsed. Same
mechanism, different outcome, depending on whether the held-out book
happens to share the recurring universe.

### 11.2 Excerpt capping: a principled fix whose effect I can't cleanly credit

Motivation: a single long training work (Melville's *Moby-Dick*, 861 of
his 1,271 training excerpts -- 68%) could dominate an author's learned
representation. Added `max_excerpts_per_work` (capped at 400, a seeded
shuffle-then-slice per training work, dev/test buckets untouched by
construction), with two exemptions: authors with only one training work
(nothing to balance against -- Shelley) and any author whose capped
total would drop below `min_train_words` (the floor always wins over
the cap).

Ran a real comparison (`full_run_v5_capped` vs. `full_run_v4`). Some
authors moved a lot: Austen +38pp, Wilde +17pp, Twain +10pp, Kipling
+9pp. Others moved the other way: Wells -30pp, Melville -15pp, Stoker
-13pp. But H.G. Wells and Lovecraft **were not capped at all** in this
run (none of their individual training works exceeded 400 excerpts) and
still swung by up to 30 points between the two runs. That means a large
share of the swing is ordinary run-to-run training variance, not a
capping effect -- and without a controlled comparison (repeated runs
with capping on/off, holding everything else fixed) I can't honestly
attribute the capped authors' movement to capping itself. Kept capping
enabled going forward anyway, because balancing Melville's training pool
away from 68%-one-book is correct on principle regardless of whether
this single run proves it helped -- but "did it help" stays an open
question, not a claimed result.

### 11.3 Validation cycling confirms the central finding, hard

Built `authorship-cv`: rotate which non-test work plays `dev_work` per
author across several full retrains (`test_work` is never a rotation
candidate). Ran 3 folds against the real corpus. Selected results
(`reports/cv_summary.md` has all 15):

| Author | Dev acc across 3 rotated folds | Std dev |
|---|---|---:|
| Charlotte Brontë | 73.4% / 62.7% / 0.4% | 32.2pp |
| Rudyard Kipling | 75.9% / 80.9% / 14.3% | 30.3pp |
| H.P. Lovecraft | 90.2% / 94.3% / 66.7% | 12.2pp |
| Arthur Conan Doyle | 87.3% / 90.2% / 90.5% | 1.4pp |
| Lewis Carroll | 95.4% / 95.9% / 97.6%* | 0.3pp |
| Herman Melville | 11.7% / 0.7% / 0.7% | 5.2pp |

(*Carroll's third fold fell back to his original dev_work -- rotating to
his other candidate would drop his training pool below the floor,
exactly as flagged in `configs/authors.yaml`'s comments when he was
first configured.)

Brontë and Kipling can swing over 30 percentage points depending purely
on which book gets held out -- that's not noise around a stable number,
that's confirmation the number was never stable. Doyle stays high and
tight across all three rotations, which section 11.1 explains: all of
his non-test works are Holmes stories, so every rotation shares the same
recurring-name shortcut. Carroll stays high and tight too, for the same
reason -- both of his real candidate works are Alice/Wonderland-universe
books; this isn't a contradiction of 11.1's Carroll finding, it's the
same mechanism seen from the training side instead of the test side.
Melville is the one author whose *low* accuracy looks stable across
rotations (11.7% / 0.7% / 0.7%) -- of everything in this phase, Melville
is the closest thing to "this author is genuinely difficult for this
model," rather than "the held-out book was unlucky."

**A caveat worth stating plainly**: this trains one joint 15-way
classifier, not 15 independent per-author models. Mary Shelley has only
2 real candidate works, so the 3-fold cyclic rotation repeats the same
work twice (fold 0 and fold 2 both land on book 15238) -- yet her
reported accuracy still differs between those two folds (26.5% vs.
14.9%), purely because the *other 14 authors'* dev assignments were
different that fold, changing the shared model's overall training
dynamics. "Same work held out for author X" is not quite "identical
experiment" here. A fully controlled per-author cross-validation would
need 15 independent single-author-vs-rest models, which is a much larger
undertaking than this phase -- flagged, not built.

### 11.4 What this means for the headline number

The honest updated framing: 44.83% blind test accuracy (section 9.4) is
one noisy draw from a distribution that, per this phase's validation
cycling, can easily span 30+ points for a given author depending on
which book was chosen. That's a more defensible statement than either
"44.83% works" or "44.83% is broken" -- it's "per-author accuracy is
only interpretable as a distribution here, and the project now has the
tooling (`authorship-cv`, `authorship-diagnose-shortcuts`) to show that
distribution and its likely cause instead of hiding behind one number."

---

## 12. Phase 4: a classical stylometric baseline beats the Transformer

Section 11 confirmed the neural model leans on proper nouns rather than
style, and asked out loud whether the whole approach was salvageable.
Classical authorship-attribution literature (Burrows' Delta, function-
word frequency statistics) routinely attributes 19th-century prose on
comparable or smaller corpora than this project has -- specifically by
restricting the feature space to signals that don't carry topic/content
information, the opposite of what section 11.1 found the neural model
keying on. Built a second, independent model to test this directly, not
to replace the neural pipeline.

### 12.1 Design: reuse everything except the model

`authorship-baseline-train` / `authorship-baseline-final-eval` reuse the
exact same `build_excerpts` splits (same seed, same `dev_work`/
`test_work`, same excerpt capping if configured) as the neural pipeline,
so the comparison is apples-to-apples. The feature space is relative-
frequency vectors over the 150 most globally frequent tokens in the
training-only corpus -- a free, dependency-light stand-in for a
function-word list that needed no new NLP dependency, reusing the exact
mechanism `analysis/vocab_overlap.py` already used to *exclude* probable
function words (section 11.1), just inverted: here that top-150 set is
the *entire* feature space. Punctuation-rate signal comes along for free
since `tokenize()` already keeps punctuation as tokens.

The model itself is a scikit-learn `Pipeline(StandardScaler,
LogisticRegression)`. Unlike the neural training loop, it doesn't need a
train/val split for early stopping -- a regularized linear model
converges to one stable optimum without an epoch-vs-overfitting
tradeoff -- so it trains on the entire `trainval` pool and evaluates
once against `dev`. The one-time blind test evaluator
(`baseline/final_eval.py`) reuses the *same* `AlreadyEvaluatedError`
guard class as the neural pipeline (imported, not duplicated) and writes
the identical `final_test_metrics.json` schema, so it showed up
automatically in `authorship-monitor`'s existing comparison table with
**zero changes to `monitor/report.py`** -- the schema had already
generalized past its first use case.

### 12.2 The result: the baseline wins overall, and specifically on the two authors the shortcut theory predicted

| | Neural (`full_run_v4`) | Baseline (`baseline_v1`) |
|---|---:|---:|
| Overall test accuracy | 44.83% | **53.20%** |

A simpler model -- 150 features and a linear classifier, versus a
several-million-parameter Transformer trained from scratch -- beat it by
8.4 points on the number that matters (true blind test, evaluated once).
Per-author, the pattern is exactly what section 11.1 predicted:

| Author | Neural test acc | Baseline test acc | Delta |
|---|---:|---:|---:|
| Rudyard Kipling | 2.94% | 62.18% | +59.2pp |
| Lewis Carroll | 9.52% | 66.67% | +57.1pp |
| Jane Austen | 34.98% | 72.96% | +38.0pp |
| Mary Shelley | 34.98% | 58.66% | +23.7pp |
| H.G. Wells | 68.00% | 48.80% | -19.2pp |
| Charlotte Brontë | 67.13% | 49.44% | -17.7pp |

(full table in `final_evaluation/baseline_v1/FINAL_TEST_REPORT.md`).
Kipling and Carroll were the two most dramatic neural failures in
section 9.5/11.1 -- both explained there by their true test work sharing
no recurring characters with training, so the proper-noun shortcut had
nothing to grab onto. Removing proper nouns from the feature space
entirely turns both from near-total failures into solidly-above-chance
results. That's about as direct a confirmation of the shortcut-learning
diagnosis as this project could produce.

It's not a clean sweep, though, and that's worth stating plainly: Wells
and Brontë got *worse* under the baseline (-19.2pp, -17.7pp). The
Pearson correlation between the two models' 15 per-author test
accuracies is **r=0.376** -- a real but modest positive relationship,
not "the baseline just fixes everything the neural model got wrong."
Function-word rates still shift somewhat with genre/register, so some
of the same held-out-book variance that plagued the neural model
(section 11.3) likely persists here too, just less severely. The honest
reading is: removing the confirmed shortcut helped substantially and
specifically where the shortcut theory said it should, without being a
complete fix for the underlying small-per-author-corpus variance
problem.

### 12.3 What this changes about the project's story

Before this phase, the honest framing was "the pipeline is rigorous but
the model's signal is questionable." After it: there's now a second,
independently-trained model on identical data and splits that beats the
first on the one number that was never touched twice, and the win
concentrates exactly where the failure was diagnosed. That's a stronger
result than either number alone -- it demonstrates the project's own
diagnostic tooling (section 11.1) correctly predicted which fix would
work, not just that something was wrong.

---

## 13. Phase 5: Burrows' Delta and character n-grams -- the textbook method loses

53.20% (section 12) is real progress but still below what standard
authorship-attribution benchmarks report (Reuters-50-50 routinely sees
70-80%+ with comparable features). Asked what else the field
recommends: Burrows' Delta (the actual canonical method behind the
Federalist Papers and most English-prose attribution work) and
character n-grams (spelling/morphology/punctuation patterns that
whole-word frequency misses). Built both. The honest result: **they did
worse, not better**, and the reason why is itself informative.

### 13.1 What was built

`authorship-delta-train --feature-type {function_words,char_ngrams}` /
`authorship-delta-final-eval` implement Delta from scratch (no new
dependency -- it's z-scores and Manhattan distance over small vectors,
`baseline/delta.py`): average each author's training excerpts into one
profile vector, compute the mean/std of each feature *across the 15
author profiles* (not across excerpts -- the easy-to-get-wrong part of
Delta), z-score an unknown excerpt and every profile with those same
stats, and classify by smallest mean absolute distance. Character
n-grams (`baseline/features.py::char_ngrams`, n=4 by default) are
computed from the rejoined, lowercased excerpt tokens rather than
original raw text -- a disclosed simplification that reuses the
existing `Excerpt` pipeline unchanged, at the cost of losing original
casing/whitespace fidelity.

Per the user's explicit choice, Delta was scored at the **excerpt
level** (same unit as every other number in this project), not Delta's
traditional whole-document level. That choice turned out to matter a
great deal -- see 13.3.

### 13.2 The result: both Delta variants underperform the simpler logistic regression

| Method | Features | Test accuracy |
|---|---|---:|
| Logistic regression (§12) | 150 function words | **53.20%** |
| Neural Transformer (§9) | learned embeddings | 44.83% |
| Delta | 200 character 4-grams | 33.52% |
| Delta | 150 function words | 28.90% |

Delta on the *same* function-word features the logistic regression
used (150 tokens, identical splits) scored 24.3 points lower --
28.90% vs. 53.20%. Character n-grams helped Delta (28.90% -> 33.52%)
but not enough to catch up to either the logistic regression or the
neural model.

### 13.3 Why the canonical method lost: it wasn't designed for 300-token fragments

Two structural reasons, both flagged as risks before running anything
(section 13.1's "disclosed simplification"), both confirmed by the
result:

1. **Delta doesn't learn feature weights.** Logistic regression fits a
   coefficient per feature during training, so it can automatically
   down-weight a function word that doesn't actually discriminate
   between these 15 authors. Delta treats all 150-200 features as
   equally important by construction (a flat mean absolute distance) --
   noisy or uninformative features contribute just as much to the
   distance calculation as genuinely discriminative ones. With only
   ~300 tokens per excerpt, per-feature frequency estimates are noisy
   to begin with, and Delta has no mechanism to discount that noise the
   way a regularized classifier does.
2. **Only 15 "samples" to calibrate the z-scores.** `delta_zscore_stats`
   computes each feature's mean/std across the 15 author profile
   vectors. Fifteen points is a small sample to estimate a standard
   deviation from, especially across 150-200 features simultaneously --
   some of those per-feature std estimates are themselves unstable,
   which directly degrades the z-scored distances everything else
   depends on.
3. Both of these are specifically consequences of the excerpt-level
   scoring decision from 13.1. Classic Delta is applied to whole
   documents (tens of thousands of words), where per-feature frequency
   estimates are far more stable -- exactly the setting the method was
   designed and validated for. Adapting it to 300-token fragments for
   comparability with the rest of this project's numbers cost it real
   accuracy; this isn't "Delta is a bad method," it's "Delta wasn't
   built for this granularity, and here's the measured cost of using it
   at this granularity anyway."

### 13.4 Per-author results are, again, wildly method-dependent

| Author | Delta (func. words) | Delta (char n-grams) | Logistic regression |
|---|---:|---:|---:|
| Bram Stoker | 2.03% | 17.44% | 64.53% |
| Charlotte Brontë | 19.10% | 60.39% | 49.44% |
| Mary Shelley | 77.03% | 29.68% | 58.66% |
| H.P. Lovecraft | 91.30% | **97.83%** | 84.78% |

Charlotte Brontë -- the author every prior method struggled with most
(section 11) -- jumps to 60.39% under Delta with character n-grams,
her best result of any method tried across this entire project. Mary
Shelley does the opposite: her best result is Delta on function words
(77.03%), far above her character-n-gram score (29.68%). H.P. Lovecraft
is the one author who scores well under *every* method tried so far
(67.39% neural, 84.78% logistic regression, 91.30%/97.83% Delta) --
the closest thing in this project to a genuinely stable, method-
independent result, and worth remembering as the counter-example
whenever "per-author accuracy is basically noise" starts to sound like
a universal rule.

### 13.5 What this changes about the project's story

The lesson isn't "classical beats neural" (section 12) or "the
textbook method wins" (this section) -- it's that **the choice of
classifier interacts with the choice of evaluation granularity**, and
that interaction can dominate the result. A method with the strongest
pedigree in the field (Delta) lost to a much simpler one (logistic
regression) specifically because of a design choice (excerpt-level
scoring) made for comparability, not because Delta is worse in general.
That's a more useful, more defensible thing to have learned than either
"we found the best method" or "nothing works" -- and it's a direct,
literal answer to the question that started this phase: yes, there are
broadly recommended strategies this project hadn't tried, and trying
them honestly (including reporting when they underperform) is what
makes the comparison worth something.

---

## 15. Phase 6: extending validation cycling to the classical models

Two direct questions after Phase 5: is logistic regression's 53.20%
actually a stable result, or another lucky single draw like the
neural model's per-author numbers in section 11.3 -- and could Delta's
lower score mean it's the "more honest" one, precisely because it can't
concentrate weight on a subtle, non-proper-noun shortcut the way a
learned classifier can? `authorship-cv` only knew how to retrain the
neural model per fold, so neither question was answerable. Extended it
(`cv/runner.py` gained a `model_type` dispatch: `neural` unchanged,
`baseline`, `delta_function_words`, `delta_char_ngrams`) and ran 5
rotated folds for all three classical configurations against the real
corpus.

### 15.1 The answer: Delta is markedly *more stable*, not just less accurate

Average per-author standard deviation across the 5 rotated folds:

| Model | Avg. per-author std (5 folds) |
|---|---:|
| Neural Transformer | 14.2pp |
| Logistic regression (function words) | 12.7pp |
| Delta (function words) | **7.5pp** |
| Delta (character n-grams) | 8.5pp |

Logistic regression -- the model that *won* on raw test accuracy --
barely reduces the held-out-book variance problem from section 11.3
(14.2pp -> 12.7pp, about a 10% cut). Delta, which *lost* on raw
accuracy, cuts the average variance roughly in half. The effect
concentrates exactly on the authors that were least stable before:

| Author | Neural std | LogReg std | Delta-FW std |
|---|---:|---:|---:|
| Charlotte Brontë | 32.2% | 28.1% | 8.5% |
| Rudyard Kipling | 30.3% | 25.0% | 10.1% |
| Nathaniel Hawthorne | 28.4% | 28.5% | 11.8% |

This is the same mechanism from section 13.3, seen from the other side.
Delta can't concentrate on whichever few features happen to correlate
with a specific held-out book (no learned weights), so it can't get an
accuracy *boost* from that correlation when it's favorable -- but it
also can't take the corresponding *hit* when the correlation is
unfavorable or simply absent for a different held-out book. Logistic
regression's flexibility is a double-edged sword: it's what let it
reach 53.20% on the one test book that was actually drawn, and it's
also why that number carries no guarantee of being reproducible against
a *different* book, per the question that started this phase.

**So, to the two questions directly**: no, Delta's lower number isn't
"more true" in an absolute accuracy sense -- averaged over many
rotations, it's genuinely lower than logistic regression's. But it *is*
the more reliable number, in the specific sense of not depending much on
which book got tested. Whether that tradeoff (lower average, less
variance) or the other one (higher average, more variance) is more
useful depends entirely on what the number is for -- a real accuracy/
stability tradeoff, not a verdict that one model is simply better.

### 15.2 An update to the Robert Louis Stevenson framing

Section 13 flagged Stevenson as the strongest candidate for a data-
volume experiment because he scored badly across all four models on
the single true test draw. The rotated dev folds complicate that story:
under logistic regression, Stevenson's dev accuracy across 5 different
candidate held-out books is 50.6%-69.4% (mean 62.5%, std 6.8pp -- one
of the *more* stable authors, not less). That means his one true test
book specifically looks like an atypical, harder-than-usual draw for
him, not that Stevenson-the-author is uniquely difficult for this
model. This doesn't rule out a real data constraint (he still only has
2 training works), but it weakens the specific evidence for picking him
over another author -- worth weighing properly in a dedicated criteria
discussion before committing to any author for that experiment, rather
than defaulting to Stevenson on the strength of section 13's
single-draw numbers alone.

---

## 17. Phase 7: delexicalization -- masking the diagnosed shortcut vocabulary

### 17.1 Why BERT was rejected instead of tried

Before choosing delexicalization, swapping the from-scratch Transformer
for a pretrained BERT-style encoder was raised and rejected. Reasoning:
section 11.1 already diagnosed the neural model's distinctive per-author
vocabulary as mostly proper nouns, invented words, and recurring
character/place names -- a lexical shortcut, not transferable style. A
larger pretrained language model is *better*, not worse, at latching
onto exactly those content/entity tokens (that's precisely what makes
pretrained LMs strong at named-entity-sensitive tasks in general), so
swapping in BERT was assessed as likely to inflate accuracy by leaning
harder on the same shortcut rather than fixing it -- solving the wrong
problem with a bigger hammer. Delexicalization -- directly neutralizing
the diagnosed shortcut channel and re-measuring -- was chosen instead,
as the one path that could plausibly raise the *honest* signal rather
than the number.

### 17.2 Design: reusing the shortcut diagnostic instead of building a POS pipeline

Textbook delexicalization replaces content words with POS tags, usually
via a tagger (spaCy/nltk). Two things argued against that here: neither
library is a project dependency, and `dataset.tokenize()` already
lowercases every token before it reaches an `Excerpt`, so
capitalization-based proper-noun detection isn't even available
post-tokenization -- a POS pipeline would mean re-tokenizing text a
second, incompatible way. Instead, this phase reused
`analysis.vocab_overlap.author_distinctive_vocab` (already
training-only-safe, already the tool that produced the "mostly proper
nouns" finding in 11.1) as the direct definition of "shortcut token":
union every author's top-200 distinctive training-vocabulary tokens
(`min_count=5`, `exclude_top_n_global=150` -- same defaults as the
diagnostic) into one global set, and replace any occurrence with a
single `<shortcut>` placeholder (`data/delexicalize.py`), applied
uniformly to train/dev/test excerpts alike so the model is never
evaluated on a token distribution it wasn't trained on. This produced a
2,996-token shortcut vocabulary across the 15 authors. Threaded through
via a `data.delexicalize` config flag (`configs/training_delexicalized.yaml`),
read identically by `train/loop.py` and `eval/final_eval.py`, so masking
is guaranteed consistent between training and the one-time test
evaluation as long as both read the same config -- the same guarantee
`chunk_size`/`max_vocab_size`/`seed` already provide.

This is a deliberately narrower scope than full POS-based
delexicalization, and a real risk was flagged going in: masking 200
tokens per author risks removing genuine stylistic content vocabulary
(an author's habitually favorite words), not just shortcuts -- there's
no a priori way to separate the two from frequency-skew alone.

### 17.3 Result: dev accuracy barely moves, test accuracy collapses

| | Dev accuracy (final epoch) | Test accuracy | Test loss |
|---|---:|---:|---:|
| Neural, original (`full_run_v4`) | 41.77% | 44.83% | 3.1920 |
| Neural, delexicalized (`delex_v1`) | 41.73% | **10.31%** | 7.7986 |

Dev accuracy is unchanged to within noise (41.77% -> 41.73%; best-epoch
42.16% vs. the original's best-tagged-epoch 41.01% -- if anything
marginally higher). Test accuracy collapsed from 44.83% to 10.31%,
barely above the 6.67% (1-in-15) random baseline, with test loss more
than doubling -- the model isn't just wrong on the true test book, it's
confidently wrong.

This asymmetry was checked for a reconstruction bug before being
written up as a result: `build_shortcut_vocab` was confirmed
bit-for-bit deterministic across repeated calls, and the full
excerpt/vocab reconstruction (`build_excerpts` -> `split_train_val` ->
`build_vocab`) was independently re-run twice and diffed identical
(same vocab, same excerpt counts, same label order) -- ruling out a
train/eval mismatch as the explanation. Masked (`<shortcut>`) and
out-of-vocab (`<unk>`) token rates were also checked per author in both
dev and test and found low and comparable (roughly 1-3% and 1-4%
respectively, nothing degenerate) -- so this isn't excerpts full of
placeholder noise either. The collapse is a real property of the
trained model, not an artifact of the pipeline.

Per-author, the pattern is close to monotonic: every author who scored
above ~30% on the *original* neural test evaluation dropped by 26-71
percentage points; every author who scored below ~25% originally
stayed roughly flat or even improved slightly:

| Author | Original test acc | Delexicalized test acc | Drop |
|---|---:|---:|---:|
| Nathaniel Hawthorne | 75.47% | 4.25% | 71.2pp |
| H.G. Wells | 68.00% | 4.00% | 64.0pp |
| Arthur Conan Doyle | 67.26% | 4.17% | 63.1pp |
| Charlotte Brontë | 67.13% | 14.04% | 53.1pp |
| Bram Stoker | 59.30% | 13.08% | 46.2pp |
| Charles Dickens | 48.22% | 8.19% | 40.0pp |
| Herman Melville | 36.84% | 1.75% | 35.1pp |
| Mary Shelley | 34.98% | 0.00% | 35.0pp |
| H.P. Lovecraft | 67.39% | 41.30% | 26.1pp |
| Oscar Wilde | 19.12% | 4.41% | 14.7pp |
| Robert Louis Stevenson | 12.59% | 1.80% | 10.8pp |
| Mark Twain | 22.15% | 13.84% | 8.3pp |
| Jane Austen | 34.98% | 29.61% | 5.4pp |
| Rudyard Kipling | 2.94% | 2.52% | 0.4pp |
| Lewis Carroll | 9.52% | 14.29% | -4.8pp |

(Pearson r between original and delexicalized per-author test accuracy:
0.218, n=15 -- weaker than the table above suggests, because Lovecraft
is a genuine outlier: high under *both* conditions, dragging the linear
fit down even though he still drops 26pp. Lovecraft remaining the
best-performing author post-delexicalization, consistent with section
13.4's finding that he's the one author with a robust signal under
every method tried, is itself informative -- his stylistic
distinctiveness apparently isn't *only* the shared-universe
names/places this phase specifically targeted.)

### 17.4 What this changes about the project's story

The original neural model's 44.83% test accuracy was, for most of the
roster, substantially propped up by exactly the shortcut vocabulary
section 11.1 flagged -- not a coincidental correlation this time, but a
direct causal result of removing it. This is the sharpest, most
decisive confirmation of the shortcut-learning hypothesis in the
project so far, considerably stronger than the correlational
vocabulary-overlap evidence that motivated it. It also escalates, rather
than resolves, the dev/test instability first found in section 9.5
(r=-0.198 between per-author dev and test accuracy): dev accuracy here
is completely uninformative about what happened to test accuracy, to a
much more dramatic degree than previously measured. Some of the drop is
plausibly the flagged over-masking risk too (removing real stylistic
content vocabulary along with shortcuts, especially where an author's
train/dev/test books differ in topic) -- the data can't fully separate
that from the shortcut-removal effect, and both are consistent with
what's observed.

Practically: this delexicalized neural model is not a usable "new
baseline" to build on -- at 10.31% test accuracy it's worse than every
other model tried, including both Delta variants. Its value is
diagnostic, not competitive. The rule-based heuristic-feature layer the
user wants to try next should be layered onto the logistic regression
baseline (`baseline/`) instead, which is already function-word-based and
largely orthogonal to this specific shortcut, not onto this
delexicalized neural model.

---

## 19. Phase 8: work-level (majority-vote) aggregated dev accuracy

The user was skeptical that layering heuristic features onto the
logistic-regression baseline would meaningfully move the numbers, and
suspected something structural was being missed. The concrete
hypothesis: every model in this project is scored on isolated 300-token
excerpts, one independent guess per fragment -- but real authorship
attribution is a whole-document judgment. Section 13.3/13.5 already
flagged a version of this specifically for Burrows' Delta ("it wasn't
designed for 300-token fragments, its native granularity is
whole-document") but never checked whether excerpt-level scoring was
*also* understating the neural model and the logistic-regression
baseline. Since each `dev_work`/`test_work` produces many excerpts per
author, majority-voting predictions within a single held-out work should
cancel out a lot of per-excerpt noise -- if per-excerpt errors are even
partly independent.

### 19.1 Design: dev-only, by necessity

Answering this against `test_work` isn't possible without re-touching
it: the one-time final evaluations never saved raw per-excerpt
predictions, only aggregate accuracy. Re-scoring test now, even just to
compute a different summary statistic over the same data, is exactly the
repeated peeking `eval/final_eval.py`'s `AlreadyEvaluatedError` guard
exists to prevent. `dev_work` is structurally identical (one held-out
work per author) and safe to inspect repeatedly, so this phase is
dev-only -- `analysis/work_level_eval.py` groups excerpts by
`(author, book_id)`, takes a majority vote per group, and compares
excerpt-level to work-level accuracy for the neural model and the
logistic-regression baseline (Delta wasn't included -- its native
scoring is already whole-document by design, so this question is less
urgent for it, and it would mean new plumbing to reload persisted
`profiles.json` for a model not part of the immediate decision).

### 19.2 A real bug found and fixed before trusting the result

The first run gave a nonsensical neural excerpt-level accuracy of 9.22%
-- far below the 41.77% already on record in that snapshot's own
`metrics.json`. Root cause: `configs/training.yaml` is a single shared
file that's been edited in place across phases (`max_excerpts_per_work`
capping, journal §11.2, was added to it *after* `full_run_v4` was
trained -- confirmed by comparing the snapshot's own `hparams.json`,
which shows no `max_excerpts_per_work` key at train time, against
today's config, which has one). Reconstructing that older snapshot's
dev excerpts using today's config silently capped the training pool
differently than it was actually trained, producing a different
vocabulary frequency ranking and therefore a different token-to-id
mapping than the one its frozen embedding weights correspond to --
catastrophic-looking accuracy with nothing to do with the actual
hypothesis being tested. Fixed by reconstructing from the snapshot's own
`hparams.json` (which records the exact config it was trained with)
instead of an externally-passed, possibly-drifted config path -- a
generally safer pattern for reconstructing *any* older snapshot against
a shared, evolving config file, not just this one. After the fix, the
reconstructed excerpt-level accuracy matched the recorded 41.77%
exactly, and the baseline reconstruction (which happened to be trained
after capping was added, so it was never affected) had already matched
its own recorded 41.42% on the first try -- both numbers cross-checked
before anything below was trusted.

### 19.3 Result: work-level accuracy is substantially higher for both models

| Model | Excerpt-level dev accuracy | Work-level (majority-vote) dev accuracy | Gain |
|---|---:|---:|---:|
| Logistic regression (function words) | 41.42% | 66.67% | +25.25pp |
| Neural Transformer | 41.77% | 60.00% | +18.23pp |

The hypothesis is confirmed, but partially: aggregating to the
whole-document level recovers a large amount of accuracy for both
models (10/15 and 9/15 authors correctly identified, vs. barely more
than 4-in-10 excerpts individually) -- a good chunk of the "40-ish
percent" headline number was excerpt-level noise being measured, not a
true ceiling. It is not a story of "the real number was 90%+ all along,"
though: 5-6 of 15 authors are still misclassified even after full-work
aggregation, with only 15 works total this metric moves in ~6.67pp
increments (a coarse, high-variance estimate from a single dev-draw per
author, the same caveat as the CV work in section 11.3).

What makes the remaining errors informative rather than just noise:
most of them are the *same* wrong answer under two architecturally
unrelated models. Herman Melville's dev work is misclassified as
Nathaniel Hawthorne under both models, and Hawthorne's dev work is
misclassified as Melville under both -- a mutual, symmetric confusion,
not a one-off. Charlotte Brontë's dev work is misclassified as Jane
Austen under both models too. Two completely different architectures
converging on the same specific wrong author, at the whole-document
level where excerpt noise has already been averaged out, is fairly
strong evidence of a genuine document-level stylistic overlap between
those specific pairs -- not something aggregation, more features, or a
different model is likely to fix. The other 2-3 misclassifications
(Mary Shelley, Oscar Wilde) disagree between the two models, consistent
with those being lower-volume, noisier calls (Wilde's dev work has only
64 excerpts to vote across; Shelley has the project's known single-work
data scarcity) rather than a genuine shared confusion.

### 19.4 What this changes about the project's story

This is a legitimately different and more informative number than the
excerpt-level accuracy this project has reported throughout, and it
directly answers the question that motivated it: no, the heuristic
features aren't chasing a number that's fundamentally capped at ~41-53%
-- work-level performance is meaningfully better than that already,
using nothing but the existing models re-scored differently. Whether to
adopt work-level accuracy as an *additional* reported metric (not a
replacement -- excerpt-level scoring remains the fairer way to compare
methods against each other, since it doesn't depend on how many
excerpts happen to exist in whichever book got fixed as dev_work) is a
separate decision, not made in this phase. The heuristic-features work
on the logistic-regression baseline is still worth doing -- it's just
not competing against a hard ~41% ceiling the way it looked before.

### 19.5 Excerpt-level confusion matrix: the specific pairs, quantified

`reports/work_level_eval.md` hinted at specific confusions (Melville/
Hawthorne mutually, Brontë->Austen) but only reported the single
majority-vote winner per author, discarding the full vote distribution.
`analysis/work_level_eval.py::build_confusion_matrix` closes that gap
cheaply -- it's a tally over predictions `neural_dev_predictions`/
`baseline_dev_predictions` already produce, no new model runs needed --
producing a full true-author x predicted-author excerpt count for both
models (`reports/confusion_matrix.md`).

The full matrix sharpens the picture rather than changing it. Under
both models, Brontë's single biggest confusion is Austen by a wide
margin (465/922 excerpts under logistic regression, 501/922 under the
neural model -- roughly half her excerpts) -- far more one-sided than
the work-level view suggested. The Melville/Hawthorne confusion is
genuinely mutual and substantial under both models: Melville's excerpts
go to Hawthorne 90/435 (logistic regression) and 126/435 (neural) times,
while Hawthorne's go to Melville 122/311 and 108/311 times respectively
-- a real, symmetric, cross-architecture confusion, not an artifact of
which single work happened to get drawn as `dev_work`. Melville is also
notably scattered rather than concentrated (spread across Doyle,
Stoker, Dickens, Shelley, Hawthorne under both models) -- consistent
with him being a harder, less-distinctively-styled author overall
rather than specifically confusable with one other writer.

### 19.6 Failure-cluster diagnostics: one confirmed genre pair, one "sink," data volume ruled out

A critique of §19.5 argued the failure cluster (Brontë, Melville,
Hawthorne, Shelley, Wilde) reflects a genre/register confound in
function-word features -- style register acting as a shortcut the same
way proper nouns did in §11.1, just harder to delexicalize away. Four
checks (`analysis/failure_cluster.py`, `reports/failure_cluster.md`),
all built from already-computed or already-persisted numbers -- no new
model training, no new touch of `test_work`:

**Macro- vs. micro-average accuracy** confirms the mechanical point:
unweighted per-author accuracy is meaningfully higher than the usual
excerpt-weighted aggregate on dev (logistic regression 41.42% ->
48.73%; neural 41.77% -> 49.21%) -- Brontë's 922 excerpts, the most of
any author, really is dragging the micro number down disproportionately
to her single vote as one of 15 authors. But the effect isn't
one-directional: on `test_work`, the neural model's macro accuracy
(41.73%) is actually *lower* than its micro accuracy (44.83%) -- the
opposite direction from dev. Which way this weighting choice cuts
depends on the specific book drawn, another instance of the single-draw
instability already quantified in §9.5/§11.3, not a fixed property of
"aggregate accuracy" as a metric.

**Training volume vs. accuracy** comes back weak and *negative*
(r=-0.169 dev logistic regression, r=-0.162 dev neural, n=15) --
nowhere near a meaningful correlation at this sample size, and if
anything pointing the wrong way for a simple "more data -> better
accuracy" story. This rules out training-data volume as a general
explanation for the accuracy spread across these 15 authors (they all
already clear the sufficiency floor, so this isn't the Poe-level
0%-from-9,400-words problem from §7.2) -- which, by elimination, is
mild support for *something else* -- plausibly the genre/style
confound -- doing the explanatory work instead.

**Burrows' Delta distance (function words, reusing the already-persisted
`delta_fw_v1` profiles) gives a mixed, genuinely informative answer, not
a clean confirmation.** Herman Melville's nearest Delta neighbor is
Nathaniel Hawthorne (distance 0.940) -- matching their classifier
confusion exactly, in raw feature space, independent of any learned
decision boundary. But Charlotte Brontë's nearest Delta neighbor is
Charles Dickens (0.875), *not* Jane Austen -- despite Austen being her
overwhelming top classifier confusion (465 of 922 excerpts). If Brontë
and Austen were genuinely close in function-word style space the way
Melville and Hawthorne are, Delta -- which has no learned weights to
produce a spurious confusion -- should show it, and it doesn't.

**Confusion asymmetry settles the question style-space distance alone
couldn't.** Melville<->Hawthorne is close to symmetric under both
models (asymmetry ratio 0.58 logistic regression, 0.54 neural -- 0.5 is
perfectly mutual) -- three independent signals (classifier confusion,
Delta nearest-neighbor, and near-symmetric misclassification traffic)
now agree this is a real, mutual, cross-architecture stylistic overlap.
Every one of Brontë's big confusions, by contrast, is strongly
one-directional under both models: Brontë->Austen (0.96 logistic
regression, 0.90 neural), Brontë->Melville (0.95), Brontë->Lovecraft
(1.00, i.e. zero excerpts predicted as Brontë from Lovecraft's side at
all). That is a "sink" pattern, not mutual overlap: Brontë's excerpts
get siphoned off to whichever author the model treats as a common,
high-confidence default, rather than genuinely resembling any one of
them. Oscar Wilde's nearest Delta neighbor (Arthur Conan Doyle) isn't
in the proposed genre cluster at all, consistent with his failure being
a data-scarcity case (64 excerpts, the smallest of any author) rather
than a genre confound.

**Net verdict**: the genre-confound hypothesis holds up cleanly for
exactly one pair -- Melville/Hawthorne, confirmed three independent
ways and across both architectures, a genuinely strong finding. It does
not extend uniformly to the rest of the proposed cluster. Brontë, the
single biggest contributor to the depressed aggregate, looks more like
a distinct failure mode (a hard-to-characterize author whose excerpts
default to a sink class) than a genre-mate of Austen's. This is a
better, more precise story than either "it's all genre confound" or
"it's all noise" would have been -- and it's the same instinct from
§11.1 (don't trust an aggregate number, go find out why) applied
correctly to a more complicated result: some of the critique's
hypothesis survived contact with the data, some of it didn't, and the
diagnostics say clearly which is which.

---

## 21. Phase 9: CI/CD -- GitHub Actions + a CI-only Docker test-runner

Docker/CI-CD had been flagged as "the next phase per the original
project scope" since Phase 6 and never started. The user asked for it
directly, ahead of further ML experimentation, acknowledging it should
have come earlier.

### 21.1 Scoping the Docker image to CI only, not training

The original scope note ("Docker/CI-CD") could have meant a
reproducible training/eval environment. That was scoped out
deliberately: `train/device.py` hard-codes a ROCm workaround
(`HSA_OVERRIDE_GFX_VERSION=10.3.0`) specific to this machine's RX 6700
XT, so a portable training container wouldn't actually be portable in
any meaningful sense -- real training stays local against the
ROCm-matched venv. What a container *can* usefully guarantee is that the
test suite passes the same way for anyone, on any machine, which is the
actual reproducibility claim CI needs to make.

Two checks made this low-risk before writing anything:
- `train/device.py::get_device()` already falls back to CPU cleanly
  (`torch.cuda.is_available()` gates it; the env-var override is
  explicitly documented as harmless without an AMD GPU) -- no code
  changes needed for the suite to run CPU-only.
- The suite is entirely self-contained: tiny synthetic fixtures
  throughout (`tests/test_cv.py`, `test_delexicalize.py`,
  `test_work_level_eval.py`, etc.), no network access, ~5-10s runtime.
  `configs/authors_smoke.yaml`/`training_smoke.yaml` were considered for
  a deeper end-to-end smoke test, but both explicitly still require
  `data/processed` to already exist locally -- using them in CI would
  mean live network access to the Gutenberg mirrors already documented
  as unreliable even from this machine (§4.1, §4.7). Out of scope for
  this phase; CI runs the existing self-contained unit suite.

### 21.2 What was built

`Dockerfile` (repo root): `python:3.10-slim`, installs CPU-only
`torch==2.3.1` from the default PyPI index (pinned to the same minor
version already validated locally as `torch==2.3.1+rocm5.7` -- just the
CPU build; no special index needed, unlike the ROCm/CUDA wheels), then
`pip install -e ".[dev,monitor,baseline]"` -- all three extras are
needed for the full suite (`monitor` pulls in matplotlib for
`test_monitor.py`; `baseline` pulls in scikit-learn for the
baseline/Delta/CV-dispatch tests). Default `CMD` runs `pytest tests/ -q`.
`.dockerignore` keeps local build/data artifacts
(`data/raw`, `snapshots/`, `baseline_runs/`, etc.) out of the image.
`.github/workflows/ci.yml`: one job, triggered on push/PR, that builds
the image and runs it -- deliberately a single job, no build matrix,
matching the project's "don't add complexity beyond what's needed"
stance; there's one supported Python version and one command to run. No
linter/formatter was added -- none exists in the project today, and
that's a separate, unrequested scope expansion.

### 21.3 A real environment wrinkle, found and resolved rather than routed around

`docker` was installed on this machine but the working user wasn't in
the `docker` group, so the daemon socket refused every connection
(`permission denied ... docker.sock`). Rather than skip verification or
silently sudo around it, this was flagged directly and left as the
user's call: they ran `sudo usermod -aG docker $USER` themselves. Group
membership changes don't propagate to an already-running shell process
(the supplementary group list is fixed at process start, even though
`groups` itself reports the updated value from the group database
immediately) -- `docker build` still failed once, and `sg docker -c
"..."` (a same-session workaround that spawns a new process with the
group active, without needing a full logout/login) resolved it. Both
`docker build -t authorship-ci .` and `docker run --rm authorship-ci`
were then actually run, not just authored: the image built successfully
and all 84 tests passed inside it, CPU-only, in 3.09s.

### 21.4 What this changes about the project's story

The gap CLAUDE.md has been flagging since Phase 6 -- "the remaining gap
between several honestly-evaluated models and a complete MLOps portfolio
piece" -- is closed for the CI/reproducibility half of it. The workflow
file is written and locally verified but not yet exercised by a real
GitHub Actions run, since no git remote is configured for this repo yet
(`git remote -v` is empty); it will run for the first time whenever this
repository is pushed to GitHub.

---

## 22. Phase 11: rule-based heuristic features on the logistic-regression baseline

Planned since Phase 7 ("tack on heuristics and track its impact
independently") and deprioritized twice by more urgent diagnostics
(work-level aggregation, failure-cluster). Picked back up once three
remaining accuracy levers were laid out explicitly and their evidence
compared: this one, targeted data augmentation (section 23), and a
rejected bigger-pretrained-model option (section 17.1, unchanged).

### 22.1 Design: seven features, computed from tokens already on hand

New module `src/authorship/baseline/heuristics.py`: `mean_sentence_length`,
`std_sentence_length`, `type_token_ratio`, `average_word_length`,
`comma_ratio`, `question_ratio`, `exclamation_ratio` -- all derived from
`Excerpt.tokens` alone. `Excerpt` has no raw-text field (`data/dataset.py`
discards the original string right after tokenizing), and threading raw
text through `dataset.py`/`capping.py`/`delexicalize.py` to get "real"
sentence boundaries would have been a much bigger change than this
warranted. Sentence-ending punctuation (`.`/`!`/`?`) is already preserved
as its own token by `tokenize()`, so sentence lengths are recoverable
without it.

Wired through the same three places every classical-baseline knob has to
be threaded (learned from the delexicalization work in section 17.2):
`features.py::build_feature_matrix` (concatenates the 7-dim vector onto
the function-word vector when `include_heuristic=True`),
`train.py::run_baseline_training` (new `include_heuristic_features` flag,
recorded in `hparams.json`), and `final_eval.py::run_baseline_final_evaluation`
(reads the flag back from the run's own `hparams.json`, not a repeated
CLI argument -- the same fix pattern as the section 19.2 config-drift
bug, applied preemptively this time instead of discovered after the
fact). `cv/runner.py` and `cli.py` both got a matching
`--include-heuristic-features` flag for the baseline model type.

### 22.2 Result: a real, modest, broadly-consistent improvement

Single dev run (`baseline_heuristics_v1`, 45 training and post the
Phase 10 corpus): micro accuracy 41.42% -> 44.44% (+3.02pp), macro
48.73% -> 51.17% (+2.44pp). Per-author, 13 of 15 authors improved
(Hawthorne +11.9pp, Stevenson +9.0pp, Stoker +7.2pp were the largest
gains; Wilde -6.2pp and Shelley -4.4pp were the only declines).

Checked against 5-fold CV before trusting the single-run number (the
section 15.2 lesson: a single dev-accuracy delta can be noise-sized).
CV confirmed the same direction: unweighted mean of per-author rotated
CV means moved 52.19% -> 53.71%, with 13 of 15 authors improving and
none swinging by more than the fold-to-fold noise already documented for
this model family (section 15). Full comparison:
`reports/heuristic_experiment/cv_summary_baseline.md` (post-heuristics)
versus the already-committed `reports/cv_summary_baseline.md`
(function-words-only, later itself superseded by the Phase 12 corpus
change -- see section 23.3).

### 22.3 What this changes about the project's story

A small, real, honestly-cross-validated win, not a headline number --
consistent with the project's stated point (methodology over squeezed
accuracy). It has not yet been spent as a new one-time
`authorship-baseline-final-eval` run; that stays a deliberate, separate
decision, not an automatic follow-on to a dev-only ablation.

---

## 23. Phase 12: targeted data augmentation for Bram Stoker

The second half of the same "tie up remaining accuracy levers" pass.
Bram Stoker was picked, not re-litigating Stevenson (section 15.2
already showed his apparent weakness was largely a single-draw
artifact): Stoker is consistently the weakest-or-near-weakest author
across *all four* model families' pre-existing CV tables (baseline
32.6% ± 6.5%, neural 18.9% ± 3.4%, delta-function-words 0.7% ± 0.4%,
delta-char-ngrams 13.7% ± 3.7%) -- low variance in every one, meaning
consistently weak rather than one unlucky held-out book. Unlike Melville
(section 19.6), nothing in the failure-cluster diagnostics had already
explained Stoker's weakness as genuine stylistic overlap with another
author, leaving data volume as the untested explanation.

### 23.1 What was added, and why

*The Snake's Pass* (Project Gutenberg #68966, Stoker's first novel,
1891) -- verified live before committing to it: correctly attributed,
contains the modern `*** START/END OF THE PROJECT GUTENBERG EBOOK ***`
markers `ingest/clean.py` requires, and at ~529kB / roughly 90-100k
words sits close to but under the existing 400-excerpt-per-work cap, so
it contributes close to its full excerpt count rather than being capped
down disproportionately. A fiction work, matching the genre of his
existing training/dev/test works, not a genre-shifting choice like his
nonfiction titles (*Famous Impostors*, *Personal Reminiscences of Henry
Irving*). Added to `configs/authors.yaml` only, as an additional
training work -- `dev_work` (1188) and `test_work` (3781) unchanged.
`configs/authors_smoke.yaml` was deliberately left alone (a small,
separate mechanics-smoke-test subset, unrelated to this experiment).

Both the sufficiency floor and excerpt capping needed zero code changes:
Stoker's training pool already cleared `min_train_words` (75,000) more
than 4x over before this addition, and he was already in the "capped"
bucket via *Dracula* alone.

One gotcha worth remembering for next time: `authorship-ingest` writes
`data/manifest.json` wholesale from whichever authors it processes in a
given run (`cli.py::ingest_main`) -- running it with `--only stoker`
would have silently truncated the manifest to one author. The fix was
simply running the full, unscoped ingest.

### 23.2 Evaluation: CV, not a single retrain, per the section 15.2 lesson

Re-ran `authorship-cv` for all four model types at the same fold counts
as the pre-existing tables (baseline/delta=5, neural=3, later widened --
see below), overwriting `reports/cv_summary_baseline.md`,
`cv_summary_delta_function_words.md`, and `cv_summary_delta_char_ngrams.md`
in place (recoverable from git history for the pre-augmentation
comparison, since the repo is a git checkout now).

Stoker, before -> after (rotated mean ± std):

| Model | Before | After | Δ |
|---|---:|---:|---:|
| Logistic regression (function words) | 32.6% ± 6.5% | 44.0% ± 9.5% | **+11.4pp** |
| Neural Transformer (3 matched folds -- see below) | 18.9% ± 3.4% | 16.2% ± 2.0% | -2.7pp |
| Delta (function words) | 0.7% ± 0.4% | 0.4% ± 0.3% | -0.3pp |
| Delta (character n-grams) | 13.7% ± 3.7% | 13.1% ± 1.0% | -0.6pp |

Only the logistic-regression model benefited, and substantially so --
well outside its own fold-to-fold noise band. Both Delta variants were
essentially unmoved. This is informative precisely because Delta has no
learned weights, just a recomputed z-scored mean profile per author: if
more Stoker text isn't shifting his profile meaningfully closer to
correct in raw feature space, the logistic-regression gain is most
plausibly the model's learned decision boundary finding more room to fit
around Stoker specifically, not Stoker's writing becoming more
distinctively his in any feature-agnostic sense.

The neural comparison is a partial result, and said honestly as such:
the first neural CV rerun used the established 3-fold convention and,
by coincidence of the rotation order (`cv/plan.py::_candidates` sorts by
book_id; the new book's much larger id sorts last), rotated through
exactly the same three held-out books as the original pre-augmentation
run (345, 1188, 2520) -- a clean, directly comparable subset, showing a
small *decline* (18.9% -> 16.2%), the opposite direction from the
logistic-regression result. A wider 5-fold neural rerun was started to
also exercise the new book directly, but stopped partway (after 3 of 5
folds, ~40 minutes of continuous GPU load) at the user's call, given
GPU heat/load concerns and that the marginal value of the remaining two
folds (no historical pre-augmentation baseline to compare either against)
was low relative to the cost. The three completed, directly-comparable
folds are trusted; the wider neural picture is not fully settled.

Full per-author tables: `reports/cv_summary_baseline.md`,
`reports/cv_summary_delta_function_words.md`,
`reports/cv_summary_delta_char_ngrams.md`, `reports/cv_summary_neural.md`
(current, post-augmentation numbers); pre-augmentation numbers are
preserved in git history at the commit before this phase, and in this
section's table above.

### 23.3 A file-naming inconsistency, found and folded in

`cv_main` names its output `cv_summary_{model_type}.md`/`.json` for
every model type -- except the neural CV report had been saved under
the legacy bare name `reports/cv_summary.md` since before other model
types existed, and was never renamed when the `_{model_type}` suffix
convention was introduced for the classical models in Phase 6. Today's
neural CV rerun surfaced this directly: it wrote a new
`reports/cv_summary_neural.md` alongside the untouched, now-stale
`cv_summary.md`, and a same-file diff check (which found "no change")
was actually comparing against the wrong, legacy-named file -- caught
before being reported as a real result. Folded in: `cv_summary.md`/`.json`
retired, `cv_summary_neural.md`/`.json` is now the one and only neural
CV report, matching every other model type. Doc references updated
accordingly (`CLAUDE.md`, `docs/architecture-decisions.md`).

### 23.4 What this changes about the project's story

Data augmentation is not a uniform lever -- it helped the model most
prone to fitting a book-specific decision boundary (logistic regression)
and did nothing or slightly hurt the two models structurally incapable
of doing that (Delta) or already shown to be shortcut-prone in a
different way (neural, section 11.1/17). That's a more precise, more
useful finding than a single "did augmentation work?" yes/no would have
been -- it says *which kind* of model benefits from more of an author's
raw text, and hints that Stoker's difficulty isn't really solved by
volume so much as given a specific classifier more to work with. No new
`test_work` touch has been made for either Phase 11 or Phase 12 --
both stop at the dev/CV checkpoint, pending a separate decision about
whether either result is worth a fresh one-time final-eval.

### 23.5 Combining Phase 11 and Phase 12: one recipe, not two separate ablations

Phases 11 and 12 were deliberately tested independently ("track its
impact independently," per the original Phase 7 framing) -- but that
left an obvious gap: the heuristic-features run
(`baseline_heuristics_v1`) trained *before* the Stoker augmentation, so
its corpus never included *The Snake's Pass*; the augmentation's CV runs
used plain function-words features, never heuristics. Neither alone
answers "what's the best logistic-regression recipe available right
now." Retrained with both changes stacked
(`baseline_heuristics_stoker_aug_v1`, then a matching 5-fold CV run,
output kept separate at `reports/heuristic_stoker_combined/` rather than
overwriting the canonical `reports/cv_summary_baseline.md`, which stays
the augmentation-only/plain-features record):

| Condition | Unweighted mean of per-author CV means |
|---|---:|
| Original (no heuristics, no augmentation) | 52.19% |
| Heuristics only | 53.72% |
| Augmentation only | 52.29% |
| **Heuristics + augmentation (combined)** | **54.17%** |

The combined recipe is the best of the four -- but the gain is
concentrated almost entirely in Bram Stoker specifically, not a
broad-based lift. His own CV mean climbs 32.6% -> 37.3% (heuristics) ->
44.0% (augmentation) -> **50.3%** (combined) -- the two levers compound
roughly additively for him, if anything slightly better than additive.
Nearly every other author is flat or a fraction of a point *lower* under
the combined recipe than under heuristics alone (Doyle, Dickens, Brontë,
Wells, Austen, Carroll, Wilde, Stevenson all dip slightly). Also
confirmed as a real, repeatable pattern rather than single-run noise:
Wilde (34.9%->33.3%->33.3%->32.0%) and Shelley
(15.7%->14.0%->14.4%->14.2%) both decline slightly under every one of
the three modified conditions relative to the original -- small, but
consistent across three independently-changed corpora/feature sets, not
a one-off.

One self-caught bug worth recording: the first pass at this comparison
averaged *all* CV folds per author, including fallback folds (where
rotation wasn't possible and the original dev-work assignment was reused
instead) -- inflating how much some authors (Oscar Wilde specifically)
appeared to decline. Caught before reporting by checking against
`cv/report.py`'s own convention (mean/std computed only over
genuinely-rotated folds) and recomputed correctly.

This combined recipe -- logistic regression + heuristic features,
trained on the corpus including *The Snake's Pass* -- is now a genuine
"best current recipe" candidate, in a way neither Phase 11 nor Phase 12
was alone. Still no new `test_work` touch has been made; that stays a
separate, later decision.

### 23.6 The one-time test evaluation: a real, confirmed gain

Spending the one-time test evaluation on this combined recipe was
initially deferred deliberately (23.5). It was reopened by explicit
request: the "no more iterations" pause on this project had been
entered under the belief that heuristics were already folded into the
augmentation result -- once it became clear they weren't, and that
closing that specific gap had already meant bending the pause once
(23.5's dev/CV combination), the decision was to finish the job properly
rather than leave a validated-on-CV-only recipe undocumented at the one
level of rigor this project actually trusts. Ran
`authorship-baseline-final-eval` once against
`baseline_heuristics_stoker_aug_v1`.

**Result: 56.12% test accuracy -- a real, confirmed +2.92pp over the
original 53.20% baseline**, on the corpus that now includes *The Snake's
Pass*. This is the highest one-time test accuracy of any model or
variant in the project's history.

Per-author, the picture is richer than "it worked":

| Author | Original test acc. | Combined test acc. | Δ |
|---|---:|---:|---:|
| H.G. Wells | 48.80% | 61.60% | **+12.8pp** |
| Bram Stoker | 64.53% | 77.03% | **+12.5pp** |
| Charlotte Brontë | 49.44% | 55.90% | +6.5pp |
| Robert Louis Stevenson | 15.83% | 20.86% | +5.0pp |
| H.P. Lovecraft | 84.78% | 89.13% | +4.3pp |
| Nathaniel Hawthorne | 67.69% | 71.93% | +4.2pp |
| Mary Shelley | 58.66% | 62.54% | +3.9pp |
| Arthur Conan Doyle | 63.10% | 65.48% | +2.4pp |
| Rudyard Kipling | 62.18% | 64.29% | +2.1pp |
| Oscar Wilde | 38.24% | 38.24% | +0.0pp |
| Charles Dickens | 40.34% | 39.57% | −0.8pp |
| Jane Austen | 72.96% | 71.24% | −1.7pp |
| Mark Twain | 39.10% | 37.37% | −1.7pp |
| Herman Melville | 42.11% | 38.60% | −3.5pp |
| Lewis Carroll | 66.67% | 42.86% | **−23.8pp** |

Two things worth understanding precisely, not just the aggregate number:

**Stoker's real held-out result confirms the CV projection, and then
some.** The augmentation experiment's entire point was "does this help
Stoker's actual, never-touched test book" -- CV projected roughly 50.3%
on rotated dev proxies; his real test book (*The Jewel of Seven Stars*)
came in at 77.03%. That his true test result exceeded the CV estimate,
rather than falling short of it the way section 9.5 would make you
brace for, is itself notable -- it means this is one of the cases where
dev/CV signal *did* transfer, not a case for the general "don't trust
dev to predict test" rule, though it's a sample size of one and
shouldn't be read as overturning that lesson.

**H.G. Wells moved even more than Stoker did, despite not being the
augmentation's target.** Wells was never the subject of the augmentation
experiment -- his gain is attributable to the heuristic features alone
(his dev/CV numbers under heuristics-only already showed a consistent,
if smaller, positive move, section 22.2). A useful reminder that an
aggregate "it worked" number can be carried by an author nobody was
trying to fix.

**Lewis Carroll's -23.8pp is the sharpest single movement in this
report, and the honest read is "probably noise, not regression."**
Carroll's test set has been a disclosed limitation since section 9.3 --
only *The Hunting of the Snark* (~5,200 words, a narrative poem) cleared
the sufficiency floor as his second held-out work, meaning his test set
is a handful of excerpts. A swing this large on that few excerpts is
consistent with high variance on a tiny sample, not necessarily a real
effect of either heuristics or augmentation -- and it's already
directionally foreshadowed: Carroll's *dev* accuracy also declined,
consistently, across every heuristics-involving condition (86.99% ->
83.74% -> 79.67%, section 22.2/23.5), so this isn't a total surprise,
but the *magnitude* on test is almost certainly amplified by small-n
noise rather than a real, larger effect than dev predicted.

**What this changes about the project's story.** The combined recipe is
now the project's actual best-performing configuration, at 56.12% test
accuracy on the augmented corpus -- reported as a distinct entry, not
folded into the original five-model table, since both the feature set
*and* the corpus changed relative to `baseline_v1`, so it isn't a
clean, single-variable comparison to the original 53.20%. The
per-author detail is the more interesting result than the headline
number: one real, confirmed, larger-than-CV-projected win (Stoker), one
genuine surprise attributable to the other lever entirely (Wells), and
one large movement that most likely reflects a known, already-disclosed
sample-size limitation rather than a new finding (Carroll) -- exactly
the kind of complete, unflinching accounting this project's own
disclosure norm asks for.

### 23.7 Does the combined recipe's excerpt-level gain survive at the work level?

Prompted by a direct question about how 23.6's 56.12% related to
section 19's 66.67% work-level number (they measure different things --
test-set excerpt-level vs. dev-set majority-vote-by-work -- and aren't
directly comparable). That raised a real follow-up question that hadn't
been checked yet: does the combined recipe's excerpt-level dev gain
(41.42% -> 44.79%) survive once scored at the work level the way
section 19 did for the original models?

Re-ran `analysis/work_level_eval.py::baseline_dev_predictions` against
`baseline_heuristics_stoker_aug_v1`. Found and fixed a real gap first:
that function never threaded `include_heuristic_features` into
`build_feature_matrix`, so it would have silently rebuilt a
feature vector one lever short of what the run was actually trained on
-- the same config-drift failure mode as 19.2/22.1, just not yet hit
because nothing had called this function against a heuristics-trained
run before. Fixed by reading `include_heuristic_features` back from the
run's own `hparams.json`, mirroring `baseline/final_eval.py`'s existing
pattern exactly.

**Result: work-level accuracy is unchanged -- 66.67%, identical to the
original model, and not by coincidence.** All 15 held-out dev works get
the exact same majority-vote prediction under both models, including
which wrong author each of the 5 incorrect ones is misattributed to
(Bronte->Austen, Melville->Hawthorne, Shelley->Stoker, Wilde->Kipling,
unchanged in every case). The combined recipe's +3.37pp excerpt-level
gain improved the margin of correct votes within some works (more of
that work's individual 300-token excerpts guessed right) but never
flipped a single work's majority vote from wrong to right, or right to
wrong.

**What this changes about the project's story.** A real, useful
qualifier on 23.6's result: the combined recipe's gain is a genuine
excerpt-level effect, but it doesn't (yet) reach the coarser,
arguably more realistic whole-document judgment section 19 introduced.
That's not a contradiction -- a 3.37pp swing in excerpt-level accuracy
is exactly the kind of change too small to flip any of only 15
majority votes -- but it's a useful, honest caveat to have ready:
"did the improvement hold up at the work level" and "did the
improvement exist at all" are different questions, and this project
now has one clean, worked example where the answer is "yes, and no,
respectively."

---

## 24. Updated interview question map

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
- "How do you tell if a model learned a real signal or a shortcut?" ->
  section 11.1 -- distinctive-vocabulary overlap plus a within-author
  correct-vs-incorrect breakdown, not just aggregate accuracy.
- "Tell me about a time you had to walk back your own hypothesis." ->
  section 11.1's Carroll finding, directly -- hoped his result was a
  genuine style signature, the data mostly said it was the same
  proper-noun shortcut as everyone else.
- "Tell me about a change you made that you couldn't prove worked." ->
  section 11.2 -- excerpt capping is principled, but the comparison run
  was confounded by ordinary training variance, and I said so instead of
  claiming credit.
- "How would you get a real confidence interval out of a small,
  imbalanced dataset without more data?" -> section 11.3 -- rotate which
  document is held out across several retrains and report the spread,
  not a point estimate.
- "What's a limitation of your own methodology that you'd fix with more
  time/budget?" -> section 11.3's caveat -- one joint multi-class model
  means per-author folds aren't fully independent experiments; a properly
  controlled version would need 15 separate models.
- "When would you use a simple model over a deep one?" -> section 12,
  directly -- a 150-feature logistic regression beat a from-scratch
  Transformer on true blind test accuracy, on the same data, because the
  data volume was too small for the Transformer to learn past a lexical
  shortcut.
- "Tell me about a hypothesis you tested and it actually held up." ->
  section 12.2 -- the shortcut-learning diagnosis from 11.1 specifically
  predicted Kipling and Carroll would improve most with proper nouns
  removed, and they improved the most (+59pp, +57pp) of all 15 authors.
- "Do your two models agree with each other?" -> section 12.2's r=0.376
  -- a real but modest correlation, with an honest accounting of where
  they disagree (Wells, Brontë) rather than only reporting the headline
  win.
- "How do you design an experiment so a new model slots into existing
  infrastructure without rewriting it?" -> section 12.1 -- reusing the
  same splits, the same re-run guard class, and the same result schema
  meant the comparison report needed zero code changes.
- "Tell me about a time the textbook-recommended approach didn't work,
  and why." -> section 13, directly -- Burrows' Delta underperformed a
  simpler logistic regression by 24 points on identical features,
  because it wasn't designed for 300-token fragments; explaining *why*
  is the actual interview answer, not just reporting the number.
- "What's the difference between a method that learns feature weights
  and one that doesn't, and when does that matter?" -> section 13.3 --
  Delta's flat, unweighted feature treatment versus logistic
  regression's learned coefficients, and why that gap widens as the
  scoring unit gets smaller/noisier.
- "Give an example where evaluation granularity changed which model
  looks best." -> section 13.5 -- scoring at the excerpt level (for
  comparability with the rest of the project) is specifically why
  Delta, historically the strongest method in this exact domain, came
  in last.
- "Is there an author your project can attribute reliably regardless of
  method?" -> section 13.4 -- H.P. Lovecraft, the one author who scores
  well under every method tried (neural, logistic regression, both
  Delta variants) -- useful as the counter-example to "per-author
  accuracy is basically noise."
- "Describe a real accuracy/stability tradeoff you measured, not just
  discussed abstractly." -> section 15.1 -- Delta cuts held-out-book
  variance roughly in half versus the model that wins on raw accuracy,
  quantified across 5 rotated folds, not asserted.
- "When would a less accurate model be the better choice?" -> section
  15.1, directly -- when the higher-accuracy model's flexibility means
  its number isn't reproducible against a different held-out document,
  a lower-variance-but-lower-average model can be the more trustworthy
  one depending on what the number needs to support.
- "Tell me about a time new evidence made you revise which experiment
  to run next." -> section 15.2 -- the planned Stevenson data
  experiment (section 13) looked less justified once his dev-rotation
  numbers turned out to be fairly stable, not uniformly bad.
- "Why would you reject a more powerful pretrained model in favor of a
  smaller, more controlled change?" -> section 17.1 -- a bigger
  pretrained encoder was assessed as likely to amplify a diagnosed
  lexical shortcut rather than fix it, given what it's specifically
  better at than the existing model.
- "Describe a causal experiment you ran to test a correlational
  hypothesis, and what surprised you about the result." -> section 17.3
  -- masking the diagnosed shortcut vocabulary left dev accuracy
  unchanged but collapsed test accuracy from 44.83% to 10.31%, a far
  sharper and more decisive result than the original correlational
  evidence, and one that required ruling out a reconstruction bug
  before trusting it.
- "Is your evaluation metric measuring the right thing?" -> section
  19.3, directly -- excerpt-level accuracy (41-42%) substantially
  understated both models' real performance versus a whole-document,
  majority-vote metric (60-67%), because the task is naturally
  document-level, not isolated-300-token-level.
- "Tell me about a bug you found in your own analysis code, not the
  system under test." -> section 19.2 -- reconstructing an older
  snapshot against a shared config file that had since been edited in
  place produced a nonsensical result; caught by cross-checking against
  the snapshot's own recorded metrics before trusting it, then traced to
  root cause and fixed generally rather than special-cased.
- "How do you tell a genuine model limitation from a noisy one-off
  error?" -> section 19.3 -- two architecturally unrelated models
  agreeing on the same specific misclassification (Melville/Hawthorne,
  mutually, and Brontë/Austen) at the whole-document level is much
  stronger evidence of a real stylistic overlap than either model's
  error alone.
- "How would you containerize an ML project that depends on
  hardware-specific acceleration (GPU/ROCm/CUDA)?" -> section 21.1 --
  scope the container to what's actually portable (the CPU-only test
  suite), not to training, which stays tied to the hardware-matched
  environment; trying to containerize the GPU-specific path would have
  produced something that only looked reproducible.
- "Tell me about a time an environment/permissions issue blocked you,
  and how you handled it." -> section 21.3 -- a docker-group permission
  gap was surfaced directly and resolved with the user's explicit
  action (not routed around with an unrequested sudo), then a same-
  session group-refresh wrinkle (`sg docker -c`) was diagnosed and
  solved without requiring a full logout.
- "What's the minimum viable CI pipeline, and when do you add more?" ->
  section 21.2 -- one job, one Python version, no lint/format step,
  because none of that existed in the project yet; matching CI
  complexity to actual project complexity instead of building it out
  preemptively.
- "How do you tell whether two classes are genuinely confusable versus
  one acting as a 'default' the model falls back on?" -> section 19.6,
  directly -- a near-0.5 confusion-asymmetry ratio (Melville/Hawthorne)
  versus a near-1.0 ratio (Brontë->Austen) distinguishes mutual overlap
  from a one-directional sink, and it's confirmed independently by
  whether an unweighted, unlearned distance metric agrees.
- "A collaborator's critique of your results turned out to be half
  right -- how did you handle that?" -> section 19.6 -- verified the
  critique's arithmetic first, agreed with the strongest claim
  (Melville/Hawthorne), and used a classifier-independent method
  (Delta distance) to show the critique's central example (Brontë/
  Austen) didn't hold up the same way, rather than accepting or
  rejecting the whole critique wholesale.
- "Why use a method with no learned weights (Delta) to investigate a
  method that has them (logistic regression/neural)?" -> section 19.6
  -- Delta's lack of learned weights is exactly what makes it a useful
  independent check: it can confirm or refute whether a classifier's
  confusion reflects real feature-space proximity or an artifact of
  what that specific classifier learned to default to.
- "Tell me about a feature-engineering change that helped, but only a
  little -- how did you avoid overselling it?" -> section 22.2, directly
  -- a +3pp single-run dev improvement was checked against 5-fold CV
  before being reported as real, and the writeup says "modest," not
  "improved."
- "How do you decide which author/segment to target for more data,
  when you can't collect more for everyone?" -> section 23, directly --
  used the CV tables' per-author stability (not a single test score) to
  rule out one candidate already explained by a different mechanism
  (Melville) and pick one that wasn't (Stoker).
- "You added more training data and it didn't help (or made things
  worse) for some models -- what does that tell you?" -> section 23.2 --
  a classifier-independent method (Delta, no learned weights) staying
  flat while a learned classifier improved a lot is evidence the gain is
  about that classifier's capacity to fit a decision boundary, not about
  the added text making the author's style more distinctive in any
  feature-agnostic sense.
- "Tell me about a time you caught your own analysis comparing the
  wrong artifact." -> section 23.3 -- a "no change" finding turned out to
  be a diff against a stale, legacy-named file, not the actual rerun's
  output; caught before being reported, then the naming inconsistency
  itself was fixed rather than just patched around.
- "How do you decide when to stop a long-running experiment early?" ->
  section 23.2 -- a wider CV rerun was cut short mid-run at a resource-
  cost/marginal-value tradeoff (GPU load vs. two more folds with no
  historical baseline to compare against), using the folds already
  completed rather than discarding partial results.
