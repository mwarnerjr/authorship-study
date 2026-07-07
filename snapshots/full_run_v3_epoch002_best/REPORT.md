# Training snapshot: full_run_v3_epoch002_best

- Epoch: 2
- Train loss: 0.5870
- Val loss: 0.3741
- Val accuracy: 87.92%
- Held-out test accuracy: 40.83%

## Per-author validation accuracy
- Arthur Conan Doyle: 81.08%
- Bram Stoker: 74.44%
- Charles Dickens: 91.30%
- Charlotte Brontë: 93.06%
- H.G. Wells: 86.00%
- H.P. Lovecraft: 85.71%
- Herman Melville: 90.85%
- Jane Austen: 95.95%
- Lewis Carroll: 76.60%
- Mark Twain: 94.41%
- Mary Shelley: 89.58%
- Nathaniel Hawthorne: 86.96%
- Oscar Wilde: 84.48%
- Robert Louis Stevenson: 84.62%
- Rudyard Kipling: 80.00%

## Per-author held-out test accuracy
- Arthur Conan Doyle: 83.70%
- Bram Stoker: 26.13%
- Charles Dickens: 56.67%
- Charlotte Brontë: 5.10%
- H.G. Wells: 63.95%
- H.P. Lovecraft: 65.85%
- Herman Melville: 12.87%
- Jane Austen: 44.52%
- Lewis Carroll: 56.91%
- Mark Twain: 72.46%
- Mary Shelley: 25.97%
- Nathaniel Hawthorne: 4.82%
- Oscar Wilde: 7.81%
- Robert Louis Stevenson: 87.96%
- Rudyard Kipling: 70.82%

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