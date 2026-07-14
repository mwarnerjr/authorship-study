# Training snapshot: cv_fold2_epoch015_periodic

- Epoch: 15
- Train loss: 0.0331
- Val loss: 0.4091
- Val accuracy: 90.12%
- Held-out dev accuracy: 37.58%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 84.11%
- Bram Stoker: 71.43%
- Charles Dickens: 96.80%
- Charlotte Brontë: 92.11%
- H.G. Wells: 91.67%
- H.P. Lovecraft: 85.71%
- Herman Melville: 93.10%
- Jane Austen: 94.29%
- Lewis Carroll: 90.00%
- Mark Twain: 97.33%
- Mary Shelley: 92.31%
- Nathaniel Hawthorne: 92.06%
- Oscar Wilde: 90.20%
- Robert Louis Stevenson: 92.68%
- Rudyard Kipling: 87.50%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 71.01%
- Bram Stoker: 11.75%
- Charles Dickens: 71.65%
- Charlotte Brontë: 1.52%
- H.G. Wells: 38.78%
- H.P. Lovecraft: 82.35%
- Herman Melville: 0.73%
- Jane Austen: 5.48%
- Lewis Carroll: 92.68%
- Mark Twain: 85.26%
- Mary Shelley: 29.28%
- Nathaniel Hawthorne: 15.07%
- Oscar Wilde: 14.06%
- Robert Louis Stevenson: 63.80%
- Rudyard Kipling: 0.70%

## Hyperparameters
```json
{
  "data": {
    "authors_config": "cv_runs/fold2/authors.yaml",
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