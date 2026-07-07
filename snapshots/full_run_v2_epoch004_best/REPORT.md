# Training snapshot: full_run_v2_epoch004_best

- Epoch: 4
- Train loss: 0.1772
- Val loss: 0.2318
- Val accuracy: 92.66%
- Held-out test accuracy: 36.20%

## Per-author validation accuracy
- Arthur Conan Doyle: 95.58%
- Bram Stoker: 92.43%
- Charles Dickens: 94.18%
- Charlotte Brontë: 97.78%
- Edgar Allan Poe: 84.38%
- H.G. Wells: 84.78%
- H.P. Lovecraft: 96.55%
- Herman Melville: 96.38%
- Jane Austen: 96.95%
- Lewis Carroll: 95.74%
- Mark Twain: 86.01%
- Mary Shelley: 94.85%
- Nathaniel Hawthorne: 85.21%
- Oscar Wilde: 91.84%
- Robert Louis Stevenson: 80.33%

## Per-author held-out test accuracy
- Arthur Conan Doyle: 94.71%
- Bram Stoker: 13.51%
- Charles Dickens: 54.66%
- Charlotte Brontë: 5.21%
- Edgar Allan Poe: 0.00%
- H.G. Wells: 56.40%
- H.P. Lovecraft: 65.85%
- Herman Melville: 18.16%
- Jane Austen: 37.54%
- Lewis Carroll: 94.31%
- Mark Twain: 42.37%
- Mary Shelley: 45.30%
- Nathaniel Hawthorne: 1.61%
- Oscar Wilde: 6.25%
- Robert Louis Stevenson: 80.25%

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