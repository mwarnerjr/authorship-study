# Training snapshot: full_run_v3_epoch001_best

- Epoch: 1
- Train loss: 1.3613
- Val loss: 0.7375
- Val accuracy: 75.79%
- Held-out test accuracy: 27.75%

## Per-author validation accuracy
- Arthur Conan Doyle: 77.48%
- Bram Stoker: 79.44%
- Charles Dickens: 83.98%
- Charlotte Brontë: 94.80%
- H.G. Wells: 40.00%
- H.P. Lovecraft: 71.43%
- Herman Melville: 80.99%
- Jane Austen: 90.54%
- Lewis Carroll: 72.34%
- Mark Twain: 73.43%
- Mary Shelley: 55.21%
- Nathaniel Hawthorne: 63.77%
- Oscar Wilde: 72.41%
- Robert Louis Stevenson: 23.08%
- Rudyard Kipling: 63.75%

## Per-author held-out test accuracy
- Arthur Conan Doyle: 76.21%
- Bram Stoker: 34.23%
- Charles Dickens: 50.64%
- Charlotte Brontë: 6.07%
- H.G. Wells: 30.81%
- H.P. Lovecraft: 65.85%
- Herman Melville: 5.75%
- Jane Austen: 40.20%
- Lewis Carroll: 36.59%
- Mark Twain: 31.78%
- Mary Shelley: 3.87%
- Nathaniel Hawthorne: 1.61%
- Oscar Wilde: 17.19%
- Robert Louis Stevenson: 43.83%
- Rudyard Kipling: 42.02%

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