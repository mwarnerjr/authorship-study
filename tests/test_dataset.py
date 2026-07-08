from authorship.data.dataset import (
    Excerpt,
    build_excerpts,
    build_vocab,
    chunk_tokens,
    encode,
    split_train_val,
    tokenize,
)


def test_tokenize_lowercases_and_splits_punctuation():
    tokens = tokenize("Hello, World! It's fine.")
    assert tokens == ["hello", ",", "world", "!", "it", "'", "s", "fine", "."]


def test_chunk_tokens_splits_non_overlapping():
    tokens = [f"t{i}" for i in range(10)]
    chunks = chunk_tokens(tokens, chunk_size=4)
    assert chunks == [tokens[0:4], tokens[4:8], tokens[8:10]]


def test_chunk_tokens_drops_short_remainder():
    tokens = [f"t{i}" for i in range(9)]
    chunks = chunk_tokens(tokens, chunk_size=4)
    assert len(chunks) == 2
    assert chunks[-1] == tokens[4:8]


def test_build_vocab_orders_by_frequency():
    excerpts = [
        Excerpt(tokens=["a", "a", "b"], label=0, author="X", book_id=1),
        Excerpt(tokens=["a", "c"], label=0, author="X", book_id=1),
    ]
    vocab = build_vocab(excerpts, max_vocab_size=5)
    assert vocab["<pad>"] == 0
    assert vocab["<unk>"] == 1
    assert vocab["a"] == 2  # most frequent non-special token


def test_build_vocab_respects_max_size():
    excerpts = [Excerpt(tokens=["a", "b", "c", "d"], label=0, author="X", book_id=1)]
    vocab = build_vocab(excerpts, max_vocab_size=3)  # pad + unk + 1 real token
    assert len(vocab) == 3


def test_encode_pads_and_truncates():
    vocab = {"<pad>": 0, "<unk>": 1, "a": 2, "b": 3}
    assert encode(["a", "b"], vocab, max_len=4) == [2, 3, 0, 0]
    assert encode(["a", "b", "a", "b", "a"], vocab, max_len=3) == [2, 3, 2]
    assert encode(["zzz"], vocab, max_len=2) == [1, 0]


def test_build_excerpts_holds_out_dev_and_test_work(tmp_path):
    processed_dir = tmp_path / "processed"
    (processed_dir / "authora").mkdir(parents=True)
    (processed_dir / "authora" / "1.txt").write_text(" ".join(["word"] * 20))
    (processed_dir / "authora" / "2.txt").write_text(" ".join(["devword"] * 20))
    (processed_dir / "authora" / "3.txt").write_text(" ".join(["secretword"] * 20))

    authors_cfg = {
        "authors": [
            {
                "name": "Author A",
                "slug": "authora",
                "works": [
                    {"book_id": 1, "title": "Train Work"},
                    {"book_id": 2, "title": "Dev Work"},
                    {"book_id": 3, "title": "Test Work"},
                ],
                "dev_work": 2,
                "test_work": 3,
            }
        ]
    }

    trainval, dev, test, label_names = build_excerpts(authors_cfg, processed_dir, chunk_size=5)

    assert label_names == ["Author A"]
    assert len(trainval) > 0 and all(e.book_id == 1 for e in trainval)
    assert len(dev) > 0 and all(e.book_id == 2 for e in dev)
    assert len(test) > 0 and all(e.book_id == 3 for e in test)
    # no cross-contamination between any of the three splits
    assert all("devword" not in e.tokens and "secretword" not in e.tokens for e in trainval)
    assert all("word" not in e.tokens and "secretword" not in e.tokens for e in dev)
    assert all("word" not in e.tokens and "devword" not in e.tokens for e in test)


def test_split_train_val_is_deterministic_and_covers_all():
    excerpts = [Excerpt(tokens=[], label=0, author="X", book_id=i) for i in range(20)]
    train1, val1 = split_train_val(excerpts, val_fraction=0.25, seed=42)
    train2, val2 = split_train_val(excerpts, val_fraction=0.25, seed=42)

    assert [e.book_id for e in train1] == [e.book_id for e in train2]
    assert [e.book_id for e in val1] == [e.book_id for e in val2]
    assert len(val1) == 5
    assert len(train1) == 15
    assert {e.book_id for e in train1} | {e.book_id for e in val1} == set(range(20))
