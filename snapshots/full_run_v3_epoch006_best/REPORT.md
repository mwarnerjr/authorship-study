# Training snapshot: full_run_v3_epoch006_best

- Epoch: 6
- Train loss: 0.0704
- Val loss: 0.2348
- Val accuracy: 93.67%
- Held-out test accuracy: 45.10%

## Per-author validation accuracy
- Arthur Conan Doyle: 85.59%
- Bram Stoker: 90.56%
- Charles Dickens: 97.48%
- Charlotte Brontë: 98.27%
- H.G. Wells: 96.00%
- H.P. Lovecraft: 71.43%
- Herman Melville: 92.25%
- Jane Austen: 99.32%
- Lewis Carroll: 91.49%
- Mark Twain: 95.80%
- Mary Shelley: 91.67%
- Nathaniel Hawthorne: 94.93%
- Oscar Wilde: 91.38%
- Robert Louis Stevenson: 84.62%
- Rudyard Kipling: 86.25%

## Per-author held-out test accuracy
- Arthur Conan Doyle: 87.67%
- Bram Stoker: 32.43%
- Charles Dickens: 68.74%
- Charlotte Brontë: 3.15%
- H.G. Wells: 55.81%
- H.P. Lovecraft: 39.02%
- Herman Melville: 8.97%
- Jane Austen: 81.06%
- Lewis Carroll: 92.68%
- Mark Twain: 83.05%
- Mary Shelley: 30.94%
- Nathaniel Hawthorne: 6.11%
- Oscar Wilde: 20.31%
- Robert Louis Stevenson: 75.93%
- Rudyard Kipling: 63.42%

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