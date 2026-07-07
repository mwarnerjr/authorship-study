# Training snapshot: full_run_epoch006_best

- Epoch: 6
- Train loss: 0.0669
- Val loss: 0.3238
- Val accuracy: 90.40%
- Held-out test accuracy: 39.28%

## Per-author validation accuracy
- Arthur Conan Doyle: 96.15%
- Bram Stoker: 77.08%
- Charles Dickens: 98.47%
- Charlotte Brontë: 91.67%
- Edgar Allan Poe: 40.00%
- H.G. Wells: 75.00%
- H.P. Lovecraft: 71.79%
- Herman Melville: 97.83%
- Jane Austen: 96.92%
- Lewis Carroll: 85.71%
- Mark Twain: 93.88%
- Mary Shelley: 95.71%
- Nathaniel Hawthorne: 82.73%
- Oscar Wilde: 68.42%
- Robert Louis Stevenson: 84.34%

## Per-author held-out test accuracy
- Arthur Conan Doyle: 98.24%
- Bram Stoker: 12.16%
- Charles Dickens: 72.76%
- Charlotte Brontë: 5.75%
- Edgar Allan Poe: 0.00%
- H.G. Wells: 38.95%
- H.P. Lovecraft: 68.29%
- Herman Melville: 8.97%
- Jane Austen: 50.50%
- Lewis Carroll: 93.50%
- Mark Twain: 60.38%
- Mary Shelley: 18.78%
- Nathaniel Hawthorne: 3.22%
- Oscar Wilde: 4.69%
- Robert Louis Stevenson: 84.88%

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