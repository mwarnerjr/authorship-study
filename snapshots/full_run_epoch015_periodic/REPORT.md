# Training snapshot: full_run_epoch015_periodic

- Epoch: 15
- Train loss: 0.0293
- Val loss: 0.2213
- Val accuracy: 93.99%
- Held-out test accuracy: 39.74%

## Per-author validation accuracy
- Arthur Conan Doyle: 78.85%
- Bram Stoker: 94.79%
- Charles Dickens: 96.94%
- Charlotte Brontë: 95.24%
- Edgar Allan Poe: 40.00%
- H.G. Wells: 77.08%
- H.P. Lovecraft: 82.05%
- Herman Melville: 97.10%
- Jane Austen: 98.46%
- Lewis Carroll: 85.71%
- Mark Twain: 98.64%
- Mary Shelley: 95.71%
- Nathaniel Hawthorne: 97.12%
- Oscar Wilde: 87.72%
- Robert Louis Stevenson: 91.57%

## Per-author held-out test accuracy
- Arthur Conan Doyle: 88.11%
- Bram Stoker: 33.33%
- Charles Dickens: 54.84%
- Charlotte Brontë: 3.25%
- Edgar Allan Poe: 0.00%
- H.G. Wells: 37.79%
- H.P. Lovecraft: 48.78%
- Herman Melville: 15.86%
- Jane Austen: 26.91%
- Lewis Carroll: 92.68%
- Mark Twain: 84.53%
- Mary Shelley: 23.20%
- Nathaniel Hawthorne: 9.32%
- Oscar Wilde: 20.31%
- Robert Louis Stevenson: 90.43%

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