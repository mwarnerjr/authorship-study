# Training snapshot: full_run_v3_epoch010_periodic

- Epoch: 10
- Train loss: 0.0467
- Val loss: 0.2596
- Val accuracy: 93.25%
- Held-out test accuracy: 42.31%

## Per-author validation accuracy
- Arthur Conan Doyle: 91.89%
- Bram Stoker: 90.00%
- Charles Dickens: 98.17%
- Charlotte Brontë: 93.06%
- H.G. Wells: 82.00%
- H.P. Lovecraft: 96.43%
- Herman Melville: 90.14%
- Jane Austen: 95.95%
- Lewis Carroll: 87.23%
- Mark Twain: 97.20%
- Mary Shelley: 94.79%
- Nathaniel Hawthorne: 96.38%
- Oscar Wilde: 84.48%
- Robert Louis Stevenson: 78.46%
- Rudyard Kipling: 90.00%

## Per-author held-out test accuracy
- Arthur Conan Doyle: 90.31%
- Bram Stoker: 12.16%
- Charles Dickens: 66.36%
- Charlotte Brontë: 1.52%
- H.G. Wells: 29.65%
- H.P. Lovecraft: 78.05%
- Herman Melville: 12.64%
- Jane Austen: 80.40%
- Lewis Carroll: 93.50%
- Mark Twain: 75.42%
- Mary Shelley: 44.20%
- Nathaniel Hawthorne: 4.82%
- Oscar Wilde: 20.31%
- Robert Louis Stevenson: 60.80%
- Rudyard Kipling: 70.43%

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
    "Rudyard Kipling",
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