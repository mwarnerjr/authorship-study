# Training snapshot: full_run_epoch007_best

- Epoch: 7
- Train loss: 0.0682
- Val loss: 0.2980
- Val accuracy: 92.39%
- Held-out test accuracy: 42.68%

## Per-author validation accuracy
- Arthur Conan Doyle: 86.54%
- Bram Stoker: 91.67%
- Charles Dickens: 99.13%
- Charlotte Brontë: 89.29%
- Edgar Allan Poe: 60.00%
- H.G. Wells: 87.50%
- H.P. Lovecraft: 58.97%
- Herman Melville: 94.93%
- Jane Austen: 97.69%
- Lewis Carroll: 91.43%
- Mark Twain: 94.56%
- Mary Shelley: 92.86%
- Nathaniel Hawthorne: 97.12%
- Oscar Wilde: 75.44%
- Robert Louis Stevenson: 78.31%

## Per-author held-out test accuracy
- Arthur Conan Doyle: 93.83%
- Bram Stoker: 51.35%
- Charles Dickens: 72.39%
- Charlotte Brontë: 1.30%
- Edgar Allan Poe: 0.00%
- H.G. Wells: 55.23%
- H.P. Lovecraft: 43.90%
- Herman Melville: 5.98%
- Jane Austen: 54.82%
- Lewis Carroll: 91.06%
- Mark Twain: 62.08%
- Mary Shelley: 27.07%
- Nathaniel Hawthorne: 32.80%
- Oscar Wilde: 1.56%
- Robert Louis Stevenson: 80.56%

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