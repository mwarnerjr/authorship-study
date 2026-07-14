# Training snapshot: cv_fold0_epoch006_best

- Epoch: 6
- Train loss: 0.1304
- Val loss: 0.4106
- Val accuracy: 88.08%
- Held-out dev accuracy: 46.79%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 78.02%
- Bram Stoker: 90.41%
- Charles Dickens: 89.60%
- Charlotte Brontë: 98.63%
- H.G. Wells: 69.44%
- H.P. Lovecraft: 98.15%
- Herman Melville: 94.67%
- Jane Austen: 98.73%
- Lewis Carroll: 84.31%
- Mark Twain: 80.88%
- Mary Shelley: 87.72%
- Nathaniel Hawthorne: 61.64%
- Oscar Wilde: 86.67%
- Robert Louis Stevenson: 97.44%
- Rudyard Kipling: 96.88%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 72.97%
- Bram Stoker: 26.14%
- Charles Dickens: 41.32%
- Charlotte Brontë: 96.93%
- H.G. Wells: 28.88%
- H.P. Lovecraft: 95.12%
- Herman Melville: 8.74%
- Jane Austen: 46.18%
- Lewis Carroll: 81.48%
- Mark Twain: 36.04%
- Mary Shelley: 11.05%
- Nathaniel Hawthorne: 24.62%
- Oscar Wilde: 9.38%
- Robert Louis Stevenson: 41.58%
- Rudyard Kipling: 74.38%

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