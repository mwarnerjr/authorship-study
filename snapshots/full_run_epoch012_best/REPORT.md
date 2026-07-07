# Training snapshot: full_run_epoch012_best

- Epoch: 12
- Train loss: 0.0338
- Val loss: 0.2430
- Val accuracy: 93.99%
- Held-out test accuracy: 41.25%

## Per-author validation accuracy
- Arthur Conan Doyle: 96.15%
- Bram Stoker: 91.67%
- Charles Dickens: 96.94%
- Charlotte Brontë: 95.83%
- Edgar Allan Poe: 60.00%
- H.G. Wells: 70.83%
- H.P. Lovecraft: 87.18%
- Herman Melville: 86.23%
- Jane Austen: 98.46%
- Lewis Carroll: 94.29%
- Mark Twain: 96.60%
- Mary Shelley: 97.14%
- Nathaniel Hawthorne: 96.40%
- Oscar Wilde: 89.47%
- Robert Louis Stevenson: 92.77%

## Per-author held-out test accuracy
- Arthur Conan Doyle: 97.80%
- Bram Stoker: 35.14%
- Charles Dickens: 63.80%
- Charlotte Brontë: 10.41%
- Edgar Allan Poe: 0.00%
- H.G. Wells: 41.28%
- H.P. Lovecraft: 60.98%
- Herman Melville: 2.07%
- Jane Austen: 39.87%
- Lewis Carroll: 94.31%
- Mark Twain: 68.43%
- Mary Shelley: 28.73%
- Nathaniel Hawthorne: 11.58%
- Oscar Wilde: 15.62%
- Robert Louis Stevenson: 88.89%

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