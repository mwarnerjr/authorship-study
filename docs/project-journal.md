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

### 4.5 Data quality: two "preambles" problems, exactly what was flagned upfront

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
