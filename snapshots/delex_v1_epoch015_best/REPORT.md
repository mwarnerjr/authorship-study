# Training snapshot: delex_v1_epoch015_best

- Epoch: 15
- Train loss: 0.0464
- Val loss: 0.3680
- Val accuracy: 91.57%
- Held-out dev accuracy: 42.16%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 93.33%
- Bram Stoker: 87.38%
- Charles Dickens: 89.66%
- Charlotte Brontë: 96.15%
- H.G. Wells: 82.22%
- H.P. Lovecraft: 97.56%
- Herman Melville: 91.36%
- Jane Austen: 97.40%
- Lewis Carroll: 85.11%
- Mark Twain: 96.25%
- Mary Shelley: 97.22%
- Nathaniel Hawthorne: 84.72%
- Oscar Wilde: 92.86%
- Robert Louis Stevenson: 78.57%
- Rudyard Kipling: 98.11%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 92.07%
- Bram Stoker: 32.43%
- Charles Dickens: 66.73%
- Charlotte Brontë: 1.19%
- H.G. Wells: 56.40%
- H.P. Lovecraft: 90.24%
- Herman Melville: 24.83%
- Jane Austen: 35.88%
- Lewis Carroll: 74.80%
- Mark Twain: 65.04%
- Mary Shelley: 31.49%
- Nathaniel Hawthorne: 3.22%
- Oscar Wilde: 20.31%
- Robert Louis Stevenson: 75.93%
- Rudyard Kipling: 80.54%

## Hyperparameters
```json
{
  "data": {
    "authors_config": "configs/authors.yaml",
    "chunk_size_tokens": 300,
    "delexicalize": true,
    "delexicalize_exclude_top_n_global": 150,
    "delexicalize_min_count": 5,
    "delexicalize_top_k": 200,
    "max_excerpts_per_work": 400,
    "max_vocab_size": 20000,
    "processed_dir": "data/processed",
    "val_fraction": 0.1
  },
  "delexicalize": true,
  "label_names": [
    "Jane Austen",
    "Charles Dickens",
    "Mark Twain",
    "Rudyard Kipling",
    "Herman Melville",
    "Nathaniel Hawthorne",
    "Arthur Conan Doyle",
    "Oscar Wilde",
    "Bram Stoker",
    "Lewis Carroll",
    "Charlotte Bront\u00eb",
    "Robert Louis Stevenson",
    "H.G. Wells",
    "Mary Shelley",
    "H.P. Lovecraft"
  ],
  "model": {
    "d_model": 256,
    "dim_feedforward": 512,
    "dropout": 0.1,
    "max_seq_len": 384,
    "nhead": 8,
    "num_layers": 4
  },
  "seed": 1337,
  "shortcut_vocab_size": 2996,
  "train": {
    "batch_size": 32,
    "epochs": 20,
    "learning_rate": 0.0003,
    "snapshot_every_n_epochs": 5,
    "snapshots_dir": "snapshots",
    "weight_decay": 0.01
  },
  "vocab_size": 20000
}
```

## Environment
```json
{
  "cuda_available": true,
  "device_name": "AMD Radeon RX 6700 XT",
  "git_commit": "75678d932bfa9f7ac79481dbe516b50b7491779a",
  "platform": "Linux-5.15.0-185-generic-x86_64-with-glibc2.35",
  "python_version": "3.10.12",
  "torch_version": "2.3.1+rocm5.7"
}
```