# Training snapshot: full_run_epoch004_best

- Epoch: 4
- Train loss: 0.1819
- Val loss: 0.3229
- Val accuracy: 90.18%
- Held-out test accuracy: 39.88%

## Per-author validation accuracy
- Arthur Conan Doyle: 81.73%
- Bram Stoker: 80.21%
- Charles Dickens: 98.25%
- Charlotte Brontë: 90.48%
- Edgar Allan Poe: 20.00%
- H.G. Wells: 91.67%
- H.P. Lovecraft: 89.74%
- Herman Melville: 94.93%
- Jane Austen: 98.46%
- Lewis Carroll: 94.29%
- Mark Twain: 74.15%
- Mary Shelley: 95.71%
- Nathaniel Hawthorne: 84.89%
- Oscar Wilde: 89.47%
- Robert Louis Stevenson: 92.77%

## Per-author held-out test accuracy
- Arthur Conan Doyle: 87.67%
- Bram Stoker: 14.86%
- Charles Dickens: 65.08%
- Charlotte Brontë: 2.93%
- Edgar Allan Poe: 0.00%
- H.G. Wells: 61.63%
- H.P. Lovecraft: 85.37%
- Herman Melville: 21.84%
- Jane Austen: 73.75%
- Lewis Carroll: 97.56%
- Mark Twain: 31.78%
- Mary Shelley: 40.33%
- Nathaniel Hawthorne: 1.29%
- Oscar Wilde: 12.50%
- Robert Louis Stevenson: 94.75%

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