# Training snapshot: full_run_epoch003_best

- Epoch: 3
- Train loss: 0.3176
- Val loss: 0.3542
- Val accuracy: 88.69%
- Held-out test accuracy: 35.51%

## Per-author validation accuracy
- Arthur Conan Doyle: 91.35%
- Bram Stoker: 84.90%
- Charles Dickens: 92.36%
- Charlotte Brontë: 77.38%
- Edgar Allan Poe: 40.00%
- H.G. Wells: 81.25%
- H.P. Lovecraft: 87.18%
- Herman Melville: 91.30%
- Jane Austen: 96.15%
- Lewis Carroll: 82.86%
- Mark Twain: 93.20%
- Mary Shelley: 94.29%
- Nathaniel Hawthorne: 82.01%
- Oscar Wilde: 77.19%
- Robert Louis Stevenson: 97.59%

## Per-author held-out test accuracy
- Arthur Conan Doyle: 96.04%
- Bram Stoker: 10.36%
- Charles Dickens: 42.96%
- Charlotte Brontë: 0.65%
- Edgar Allan Poe: 0.00%
- H.G. Wells: 49.42%
- H.P. Lovecraft: 97.56%
- Herman Melville: 7.36%
- Jane Austen: 45.85%
- Lewis Carroll: 96.75%
- Mark Twain: 55.08%
- Mary Shelley: 29.28%
- Nathaniel Hawthorne: 2.57%
- Oscar Wilde: 10.94%
- Robert Louis Stevenson: 99.07%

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