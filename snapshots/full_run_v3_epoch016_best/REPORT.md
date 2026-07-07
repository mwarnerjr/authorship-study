# Training snapshot: full_run_v3_epoch016_best

- Epoch: 16
- Train loss: 0.0363
- Val loss: 0.2299
- Val accuracy: 94.30%
- Held-out test accuracy: 41.62%

## Per-author validation accuracy
- Arthur Conan Doyle: 91.89%
- Bram Stoker: 97.22%
- Charles Dickens: 90.39%
- Charlotte Brontë: 97.11%
- H.G. Wells: 96.00%
- H.P. Lovecraft: 96.43%
- Herman Melville: 89.44%
- Jane Austen: 97.97%
- Lewis Carroll: 100.00%
- Mark Twain: 92.31%
- Mary Shelley: 94.79%
- Nathaniel Hawthorne: 98.55%
- Oscar Wilde: 94.83%
- Robert Louis Stevenson: 93.85%
- Rudyard Kipling: 98.75%

## Per-author held-out test accuracy
- Arthur Conan Doyle: 93.39%
- Bram Stoker: 38.29%
- Charles Dickens: 32.72%
- Charlotte Brontë: 4.88%
- H.G. Wells: 55.23%
- H.P. Lovecraft: 87.80%
- Herman Melville: 7.82%
- Jane Austen: 67.77%
- Lewis Carroll: 94.31%
- Mark Twain: 60.81%
- Mary Shelley: 43.09%
- Nathaniel Hawthorne: 12.86%
- Oscar Wilde: 17.19%
- Robert Louis Stevenson: 89.20%
- Rudyard Kipling: 78.99%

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