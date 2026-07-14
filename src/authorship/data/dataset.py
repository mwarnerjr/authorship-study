"""Tokenization, vocabulary, chunking, and the work-level train/dev/test
split used to build PyTorch datasets for the authorship classifier.

Split design: for each author, two pinned works are held out entirely --
their excerpts never appear in training:
  - `dev_work`: evaluated repeatedly *during* training/development, to
    track progress, pick snapshots, and diagnose problems. Because it's
    inspected repeatedly and used to make decisions, it is NOT a valid
    unbiased test set, even though it's a genuinely unseen document.
  - `test_work`: held out from training AND from all development-time
    evaluation. Only `authorship-final-eval` touches it, exactly once,
    after everything else is frozen -- see src/authorship/eval/final_eval.py.
Val is a random (seeded) split of excerpts drawn only from the
*remaining training* works, used to track in-sample progress and trigger
snapshots during training.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml
from torch.utils.data import Dataset

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
PAD_ID = 0
UNK_ID = 1

_TOKEN_RE = re.compile(r"[A-Za-z]+|[.,;:!?\"'()—–-]")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


def chunk_tokens(tokens: list[str], chunk_size: int) -> list[list[str]]:
    """Split into non-overlapping chunks; drop a trailing remainder that's
    less than half a chunk (too short to carry much stylistic signal)."""
    chunks = [tokens[i : i + chunk_size] for i in range(0, len(tokens), chunk_size)]
    if chunks and len(chunks[-1]) < chunk_size // 2:
        chunks.pop()
    return chunks


@dataclass
class Excerpt:
    tokens: list[str]
    label: int
    author: str
    book_id: int


def load_authors_config(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def _processed_path(processed_dir: Path, slug: str, book_id: int) -> Path:
    return Path(processed_dir) / slug / f"{book_id}.txt"


def build_excerpts(
    authors_cfg: dict,
    processed_dir: Path,
    chunk_size: int,
    max_excerpts_per_work: int | None = None,
    min_train_words: int | None = None,
    seed: int = 0,
    shortcut_vocab: set[str] | None = None,
) -> tuple[list[Excerpt], list[Excerpt], list[Excerpt], list[str]]:
    """Return (train_and_val_excerpts, dev_excerpts, test_excerpts, label_names).

    label_names is ordered to match config order -- that order is fixed
    across runs and recorded in every snapshot's hparams.

    When max_excerpts_per_work is set, each author's training-work chunks
    are capped at that many excerpts per work (a deterministic seeded
    shuffle-then-slice, not just the first N), unless capping would drop
    that author's approximate post-cap word count below min_train_words,
    in which case that author is left uncapped -- see
    src/authorship/data/capping.py. dev_work/test_work chunks are never
    capped, by construction: the cap is only ever applied to the
    `trainval` bucket below.

    When shortcut_vocab is set, every work's tokens are delexicalized
    (see data/delexicalize.py) before chunking -- applied uniformly to
    train/dev/test alike, since dev/test must see the same token
    distribution the model was trained on.
    """
    label_names = [a["name"] for a in authors_cfg["authors"]]
    trainval: list[Excerpt] = []
    dev: list[Excerpt] = []
    test: list[Excerpt] = []
    rng = random.Random(seed)

    limits: dict[str, dict] = {}
    if max_excerpts_per_work is not None:
        from authorship.data.capping import capped_work_limits  # local: avoid import cycle

        limits = capped_work_limits(
            authors_cfg, processed_dir, chunk_size, max_excerpts_per_work, min_train_words or 0
        )

    for label, author in enumerate(authors_cfg["authors"]):
        slug = author["slug"]
        dev_work_id = author["dev_work"]
        test_work_id = author["test_work"]
        decision = limits.get(author["name"])

        for work in author["works"]:
            book_id = work["book_id"]
            text = _processed_path(processed_dir, slug, book_id).read_text(encoding="utf-8")
            tokens = tokenize(text)
            if shortcut_vocab is not None:
                from authorship.data.delexicalize import delexicalize_tokens

                tokens = delexicalize_tokens(tokens, shortcut_vocab)
            chunks = chunk_tokens(tokens, chunk_size)
            if book_id == dev_work_id:
                bucket = dev
            elif book_id == test_work_id:
                bucket = test
            else:
                bucket = trainval
                if decision is not None and decision["capped"] and len(chunks) > decision["limit"]:
                    shuffled = chunks[:]
                    rng.shuffle(shuffled)
                    chunks = shuffled[: decision["limit"]]
            bucket.extend(
                Excerpt(tokens=c, label=label, author=author["name"], book_id=book_id)
                for c in chunks
            )

    return trainval, dev, test, label_names


def split_train_val(
    trainval: list[Excerpt], val_fraction: float, seed: int
) -> tuple[list[Excerpt], list[Excerpt]]:
    rng = random.Random(seed)
    shuffled = trainval[:]
    rng.shuffle(shuffled)
    n_val = int(len(shuffled) * val_fraction)
    return shuffled[n_val:], shuffled[:n_val]


def build_vocab(excerpts: list[Excerpt], max_vocab_size: int) -> dict[str, int]:
    """Vocab built from training excerpts only, to avoid test-set leakage."""
    counts: dict[str, int] = {}
    for excerpt in excerpts:
        for tok in excerpt.tokens:
            counts[tok] = counts.get(tok, 0) + 1
    most_common = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    vocab = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}
    for tok, _ in most_common[: max_vocab_size - len(vocab)]:
        vocab[tok] = len(vocab)
    return vocab


def encode(tokens: list[str], vocab: dict[str, int], max_len: int) -> list[int]:
    ids = [vocab.get(tok, UNK_ID) for tok in tokens[:max_len]]
    ids += [PAD_ID] * (max_len - len(ids))
    return ids


class AuthorshipDataset(Dataset):
    def __init__(self, excerpts: list[Excerpt], vocab: dict[str, int], max_len: int):
        self.excerpts = excerpts
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.excerpts)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        excerpt = self.excerpts[idx]
        ids = encode(excerpt.tokens, self.vocab, self.max_len)
        return torch.tensor(ids, dtype=torch.long), torch.tensor(excerpt.label, dtype=torch.long)
