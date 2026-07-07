# Training snapshot: full_run_epoch001_best

- Epoch: 1
- Train loss: 1.4001
- Val loss: 0.7890
- Val accuracy: 74.63%
- Held-out test accuracy: 31.07%

## Per-author validation accuracy
- Arthur Conan Doyle: 80.77%
- Bram Stoker: 76.56%
- Charles Dickens: 79.69%
- Charlotte Brontë: 84.52%
- Edgar Allan Poe: 0.00%
- H.G. Wells: 39.58%
- H.P. Lovecraft: 74.36%
- Herman Melville: 74.64%
- Jane Austen: 93.85%
- Lewis Carroll: 40.00%
- Mark Twain: 87.76%
- Mary Shelley: 62.86%
- Nathaniel Hawthorne: 70.50%
- Oscar Wilde: 56.14%
- Robert Louis Stevenson: 30.12%

## Per-author held-out test accuracy
- Arthur Conan Doyle: 76.21%
- Bram Stoker: 25.23%
- Charles Dickens: 40.59%
- Charlotte Brontë: 1.63%
- Edgar Allan Poe: 0.00%
- H.G. Wells: 40.12%
- H.P. Lovecraft: 75.61%
- Herman Melville: 4.83%
- Jane Austen: 53.49%
- Lewis Carroll: 44.72%
- Mark Twain: 72.25%
- Mary Shelley: 8.84%
- Nathaniel Hawthorne: 5.14%
- Oscar Wilde: 6.25%
- Robert Louis Stevenson: 53.09%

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