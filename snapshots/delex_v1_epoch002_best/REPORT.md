# Training snapshot: delex_v1_epoch002_best

- Epoch: 2
- Train loss: 0.9131
- Val loss: 0.8330
- Val accuracy: 71.72%
- Held-out dev accuracy: 32.07%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 70.48%
- Bram Stoker: 71.84%
- Charles Dickens: 62.07%
- Charlotte Brontë: 89.74%
- H.G. Wells: 80.00%
- H.P. Lovecraft: 85.37%
- Herman Melville: 62.96%
- Jane Austen: 97.40%
- Lewis Carroll: 38.30%
- Mark Twain: 92.50%
- Mary Shelley: 84.72%
- Nathaniel Hawthorne: 51.39%
- Oscar Wilde: 75.00%
- Robert Louis Stevenson: 50.00%
- Rudyard Kipling: 49.06%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 75.33%
- Bram Stoker: 8.11%
- Charles Dickens: 43.14%
- Charlotte Brontë: 0.54%
- H.G. Wells: 63.95%
- H.P. Lovecraft: 51.22%
- Herman Melville: 5.29%
- Jane Austen: 35.22%
- Lewis Carroll: 20.33%
- Mark Twain: 79.87%
- Mary Shelley: 15.47%
- Nathaniel Hawthorne: 1.93%
- Oscar Wilde: 6.25%
- Robert Louis Stevenson: 48.77%
- Rudyard Kipling: 72.76%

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