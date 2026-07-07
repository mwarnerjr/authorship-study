# Training snapshot: full_run_v3_epoch015_periodic

- Epoch: 15
- Train loss: 0.0182
- Val loss: 0.3975
- Val accuracy: 90.77%
- Held-out test accuracy: 37.96%

## Per-author validation accuracy
- Arthur Conan Doyle: 97.30%
- Bram Stoker: 88.89%
- Charles Dickens: 82.38%
- Charlotte Brontë: 98.27%
- H.G. Wells: 80.00%
- H.P. Lovecraft: 85.71%
- Herman Melville: 94.37%
- Jane Austen: 96.62%
- Lewis Carroll: 100.00%
- Mark Twain: 93.01%
- Mary Shelley: 91.67%
- Nathaniel Hawthorne: 97.83%
- Oscar Wilde: 77.59%
- Robert Louis Stevenson: 93.85%
- Rudyard Kipling: 91.25%

## Per-author held-out test accuracy
- Arthur Conan Doyle: 97.80%
- Bram Stoker: 25.23%
- Charles Dickens: 19.74%
- Charlotte Brontë: 3.90%
- H.G. Wells: 31.40%
- H.P. Lovecraft: 73.17%
- Herman Melville: 14.48%
- Jane Austen: 67.77%
- Lewis Carroll: 93.50%
- Mark Twain: 61.86%
- Mary Shelley: 27.62%
- Nathaniel Hawthorne: 12.22%
- Oscar Wilde: 7.81%
- Robert Louis Stevenson: 90.12%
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