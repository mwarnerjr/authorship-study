# Training snapshot: full_run_epoch008_best

- Epoch: 8
- Train loss: 0.0680
- Val loss: 0.2379
- Val accuracy: 93.00%
- Held-out test accuracy: 44.66%

## Per-author validation accuracy
- Arthur Conan Doyle: 90.38%
- Bram Stoker: 86.98%
- Charles Dickens: 97.16%
- Charlotte Brontë: 90.48%
- Edgar Allan Poe: 20.00%
- H.G. Wells: 89.58%
- H.P. Lovecraft: 71.79%
- Herman Melville: 100.00%
- Jane Austen: 97.69%
- Lewis Carroll: 85.71%
- Mark Twain: 99.32%
- Mary Shelley: 97.14%
- Nathaniel Hawthorne: 90.65%
- Oscar Wilde: 85.96%
- Robert Louis Stevenson: 86.75%

## Per-author held-out test accuracy
- Arthur Conan Doyle: 90.75%
- Bram Stoker: 17.12%
- Charles Dickens: 56.12%
- Charlotte Brontë: 1.74%
- Edgar Allan Poe: 0.00%
- H.G. Wells: 61.63%
- H.P. Lovecraft: 51.22%
- Herman Melville: 34.71%
- Jane Austen: 63.46%
- Lewis Carroll: 95.93%
- Mark Twain: 84.32%
- Mary Shelley: 38.67%
- Nathaniel Hawthorne: 3.54%
- Oscar Wilde: 10.94%
- Robert Louis Stevenson: 93.52%

## Hyperparameters
```json
{
  "data": {
    "authors_config": "configs/authors.yaml",
    "chunk_size_tokens": 300,
    "max_vocab_size": 20000,
    "processed_dir": "data/processed",
    "val_fraction": 0.1
  },
  "label_names": [
    "Jane Austen",
    "Charles Dickens",
    "Mark Twain",
    "Edgar Allan Poe",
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
  "git_commit": null,
  "platform": "Linux-5.15.0-185-generic-x86_64-with-glibc2.35",
  "python_version": "3.10.12",
  "torch_version": "2.3.1+rocm5.7"
}
```