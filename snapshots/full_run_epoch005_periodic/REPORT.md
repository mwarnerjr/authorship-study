# Training snapshot: full_run_epoch005_periodic

- Epoch: 5
- Train loss: 0.1125
- Val loss: 0.3252
- Val accuracy: 88.64%
- Held-out test accuracy: 34.18%

## Per-author validation accuracy
- Arthur Conan Doyle: 93.27%
- Bram Stoker: 84.90%
- Charles Dickens: 88.21%
- Charlotte Brontë: 92.26%
- Edgar Allan Poe: 40.00%
- H.G. Wells: 83.33%
- H.P. Lovecraft: 69.23%
- Herman Melville: 88.41%
- Jane Austen: 96.15%
- Lewis Carroll: 88.57%
- Mark Twain: 93.20%
- Mary Shelley: 90.00%
- Nathaniel Hawthorne: 81.29%
- Oscar Wilde: 82.46%
- Robert Louis Stevenson: 97.59%

## Per-author held-out test accuracy
- Arthur Conan Doyle: 98.68%
- Bram Stoker: 34.68%
- Charles Dickens: 36.93%
- Charlotte Brontë: 3.36%
- Edgar Allan Poe: 0.00%
- H.G. Wells: 49.42%
- H.P. Lovecraft: 80.49%
- Herman Melville: 4.37%
- Jane Austen: 34.22%
- Lewis Carroll: 95.12%
- Mark Twain: 46.82%
- Mary Shelley: 20.44%
- Nathaniel Hawthorne: 1.61%
- Oscar Wilde: 21.88%
- Robert Louis Stevenson: 98.46%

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