# Training snapshot: full_run_epoch010_periodic

- Epoch: 10
- Train loss: 0.0472
- Val loss: 0.2907
- Val accuracy: 92.66%
- Held-out test accuracy: 42.66%

## Per-author validation accuracy
- Arthur Conan Doyle: 95.19%
- Bram Stoker: 87.50%
- Charles Dickens: 94.98%
- Charlotte Brontë: 91.67%
- Edgar Allan Poe: 60.00%
- H.G. Wells: 85.42%
- H.P. Lovecraft: 82.05%
- Herman Melville: 99.28%
- Jane Austen: 99.23%
- Lewis Carroll: 82.86%
- Mark Twain: 97.96%
- Mary Shelley: 98.57%
- Nathaniel Hawthorne: 80.58%
- Oscar Wilde: 84.21%
- Robert Louis Stevenson: 96.39%

## Per-author held-out test accuracy
- Arthur Conan Doyle: 96.92%
- Bram Stoker: 23.87%
- Charles Dickens: 46.98%
- Charlotte Brontë: 1.41%
- Edgar Allan Poe: 0.00%
- H.G. Wells: 55.23%
- H.P. Lovecraft: 51.22%
- Herman Melville: 26.67%
- Jane Austen: 73.09%
- Lewis Carroll: 95.12%
- Mark Twain: 72.25%
- Mary Shelley: 37.57%
- Nathaniel Hawthorne: 3.22%
- Oscar Wilde: 20.31%
- Robert Louis Stevenson: 96.30%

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