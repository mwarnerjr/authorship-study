# Training snapshot: cv_fold0_epoch015_best

- Epoch: 15
- Train loss: 0.0069
- Val loss: 0.2382
- Val accuracy: 94.23%
- Held-out dev accuracy: 48.85%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 85.71%
- Bram Stoker: 97.26%
- Charles Dickens: 94.40%
- Charlotte Brontë: 93.15%
- H.G. Wells: 91.67%
- H.P. Lovecraft: 92.59%
- Herman Melville: 94.67%
- Jane Austen: 100.00%
- Lewis Carroll: 94.12%
- Mark Twain: 89.71%
- Mary Shelley: 96.49%
- Nathaniel Hawthorne: 95.89%
- Oscar Wilde: 91.67%
- Robert Louis Stevenson: 97.44%
- Rudyard Kipling: 98.44%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 81.89%
- Bram Stoker: 28.19%
- Charles Dickens: 49.54%
- Charlotte Brontë: 63.55%
- H.G. Wells: 49.14%
- H.P. Lovecraft: 68.29%
- Herman Melville: 11.95%
- Jane Austen: 42.86%
- Lewis Carroll: 93.52%
- Mark Twain: 33.63%
- Mary Shelley: 29.83%
- Nathaniel Hawthorne: 76.60%
- Oscar Wilde: 9.38%
- Robert Louis Stevenson: 52.48%
- Rudyard Kipling: 73.89%

## Hyperparameters
```json
{
  "data": {
    "authors_config": "cv_runs/fold0/authors.yaml",
    "chunk_size_tokens": 300,
    "max_excerpts_per_work": 400,
    "max_vocab_size": 20000,
    "processed_dir": "data/processed",
    "val_fraction": 0.1
  },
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