# Training snapshot: full_run_v2_epoch020_final

- Epoch: 20
- Train loss: 0.0217
- Val loss: 0.3141
- Val accuracy: 93.59%
- Held-out test accuracy: 41.78%

## Per-author validation accuracy
- Arthur Conan Doyle: 89.38%
- Bram Stoker: 98.92%
- Charles Dickens: 99.11%
- Charlotte Brontë: 96.67%
- Edgar Allan Poe: 75.00%
- H.G. Wells: 82.61%
- H.P. Lovecraft: 89.66%
- Herman Melville: 92.03%
- Jane Austen: 98.47%
- Lewis Carroll: 93.62%
- Mark Twain: 97.20%
- Mary Shelley: 81.44%
- Nathaniel Hawthorne: 82.39%
- Oscar Wilde: 87.76%
- Robert Louis Stevenson: 90.16%

## Per-author held-out test accuracy
- Arthur Conan Doyle: 91.63%
- Bram Stoker: 49.10%
- Charles Dickens: 75.14%
- Charlotte Brontë: 2.39%
- Edgar Allan Poe: 0.00%
- H.G. Wells: 51.16%
- H.P. Lovecraft: 65.85%
- Herman Melville: 6.90%
- Jane Austen: 49.50%
- Lewis Carroll: 97.56%
- Mark Twain: 71.40%
- Mary Shelley: 8.29%
- Nathaniel Hawthorne: 7.40%
- Oscar Wilde: 4.69%
- Robert Louis Stevenson: 85.19%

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
  "git_commit": "809ca8f4397dcff7ae7041a26dc9bf81156e8aaf",
  "platform": "Linux-5.15.0-185-generic-x86_64-with-glibc2.35",
  "python_version": "3.10.12",
  "torch_version": "2.3.1+rocm5.7"
}
```