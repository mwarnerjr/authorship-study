# Training snapshot: cv_fold0_epoch004_best

- Epoch: 4
- Train loss: 0.3424
- Val loss: 0.3755
- Val accuracy: 87.61%
- Held-out dev accuracy: 47.08%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 90.11%
- Bram Stoker: 82.19%
- Charles Dickens: 90.40%
- Charlotte Brontë: 86.30%
- H.G. Wells: 91.67%
- H.P. Lovecraft: 79.63%
- Herman Melville: 93.33%
- Jane Austen: 100.00%
- Lewis Carroll: 92.16%
- Mark Twain: 72.06%
- Mary Shelley: 78.95%
- Nathaniel Hawthorne: 94.52%
- Oscar Wilde: 93.33%
- Robert Louis Stevenson: 74.36%
- Rudyard Kipling: 92.19%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 83.51%
- Bram Stoker: 8.19%
- Charles Dickens: 62.71%
- Charlotte Brontë: 89.59%
- H.G. Wells: 54.74%
- H.P. Lovecraft: 68.29%
- Herman Melville: 7.59%
- Jane Austen: 50.17%
- Lewis Carroll: 87.04%
- Mark Twain: 7.25%
- Mary Shelley: 9.39%
- Nathaniel Hawthorne: 69.91%
- Oscar Wilde: 35.94%
- Robert Louis Stevenson: 7.92%
- Rudyard Kipling: 58.13%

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