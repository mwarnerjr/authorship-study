# Training snapshot: delex_v1_epoch010_periodic

- Epoch: 10
- Train loss: 0.0519
- Val loss: 0.4537
- Val accuracy: 88.58%
- Held-out dev accuracy: 41.62%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 84.76%
- Bram Stoker: 88.35%
- Charles Dickens: 78.45%
- Charlotte Brontë: 97.44%
- H.G. Wells: 75.56%
- H.P. Lovecraft: 87.80%
- Herman Melville: 96.30%
- Jane Austen: 96.10%
- Lewis Carroll: 87.23%
- Mark Twain: 91.25%
- Mary Shelley: 83.33%
- Nathaniel Hawthorne: 91.67%
- Oscar Wilde: 85.71%
- Robert Louis Stevenson: 92.86%
- Rudyard Kipling: 94.34%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 86.78%
- Bram Stoker: 43.69%
- Charles Dickens: 44.79%
- Charlotte Brontë: 2.49%
- H.G. Wells: 54.07%
- H.P. Lovecraft: 56.10%
- Herman Melville: 24.37%
- Jane Austen: 47.18%
- Lewis Carroll: 75.61%
- Mark Twain: 67.16%
- Mary Shelley: 23.76%
- Nathaniel Hawthorne: 9.00%
- Oscar Wilde: 6.25%
- Robert Louis Stevenson: 89.51%
- Rudyard Kipling: 82.88%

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