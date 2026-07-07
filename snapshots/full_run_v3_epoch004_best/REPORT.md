# Training snapshot: full_run_v3_epoch004_best

- Epoch: 4
- Train loss: 0.1859
- Val loss: 0.2853
- Val accuracy: 90.98%
- Held-out test accuracy: 42.94%

## Per-author validation accuracy
- Arthur Conan Doyle: 87.39%
- Bram Stoker: 96.67%
- Charles Dickens: 86.04%
- Charlotte Brontë: 97.11%
- H.G. Wells: 80.00%
- H.P. Lovecraft: 82.14%
- Herman Melville: 93.66%
- Jane Austen: 99.32%
- Lewis Carroll: 76.60%
- Mark Twain: 94.41%
- Mary Shelley: 95.83%
- Nathaniel Hawthorne: 86.96%
- Oscar Wilde: 93.10%
- Robert Louis Stevenson: 90.77%
- Rudyard Kipling: 88.75%

## Per-author held-out test accuracy
- Arthur Conan Doyle: 86.34%
- Bram Stoker: 34.68%
- Charles Dickens: 40.95%
- Charlotte Brontë: 3.80%
- H.G. Wells: 47.09%
- H.P. Lovecraft: 65.85%
- Herman Melville: 20.23%
- Jane Austen: 87.04%
- Lewis Carroll: 88.62%
- Mark Twain: 75.00%
- Mary Shelley: 29.83%
- Nathaniel Hawthorne: 5.14%
- Oscar Wilde: 28.12%
- Robert Louis Stevenson: 81.79%
- Rudyard Kipling: 65.76%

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