# Training snapshot: full_run_epoch020_best

- Epoch: 20
- Train loss: 0.0256
- Val loss: 0.2212
- Val accuracy: 94.76%
- Held-out test accuracy: 41.62%

## Per-author validation accuracy
- Arthur Conan Doyle: 88.46%
- Bram Stoker: 88.02%
- Charles Dickens: 98.69%
- Charlotte Brontë: 95.24%
- Edgar Allan Poe: 80.00%
- H.G. Wells: 81.25%
- H.P. Lovecraft: 94.87%
- Herman Melville: 97.83%
- Jane Austen: 99.23%
- Lewis Carroll: 88.57%
- Mark Twain: 96.60%
- Mary Shelley: 95.71%
- Nathaniel Hawthorne: 96.40%
- Oscar Wilde: 92.98%
- Robert Louis Stevenson: 89.16%

## Per-author held-out test accuracy
- Arthur Conan Doyle: 88.55%
- Bram Stoker: 16.22%
- Charles Dickens: 68.37%
- Charlotte Brontë: 3.04%
- Edgar Allan Poe: 0.00%
- H.G. Wells: 39.53%
- H.P. Lovecraft: 75.61%
- Herman Melville: 11.26%
- Jane Austen: 69.77%
- Lewis Carroll: 96.75%
- Mark Twain: 60.38%
- Mary Shelley: 39.23%
- Nathaniel Hawthorne: 12.22%
- Oscar Wilde: 26.56%
- Robert Louis Stevenson: 87.65%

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