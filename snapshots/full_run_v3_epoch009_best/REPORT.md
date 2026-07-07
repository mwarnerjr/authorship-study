# Training snapshot: full_run_v3_epoch009_best

- Epoch: 9
- Train loss: 0.0475
- Val loss: 0.2133
- Val accuracy: 94.20%
- Held-out test accuracy: 43.64%

## Per-author validation accuracy
- Arthur Conan Doyle: 86.49%
- Bram Stoker: 95.00%
- Charles Dickens: 97.03%
- Charlotte Brontë: 95.95%
- H.G. Wells: 88.00%
- H.P. Lovecraft: 78.57%
- Herman Melville: 94.37%
- Jane Austen: 94.59%
- Lewis Carroll: 100.00%
- Mark Twain: 92.31%
- Mary Shelley: 98.96%
- Nathaniel Hawthorne: 93.48%
- Oscar Wilde: 87.93%
- Robert Louis Stevenson: 92.31%
- Rudyard Kipling: 93.75%

## Per-author held-out test accuracy
- Arthur Conan Doyle: 86.78%
- Bram Stoker: 64.86%
- Charles Dickens: 67.09%
- Charlotte Brontë: 2.82%
- H.G. Wells: 34.88%
- H.P. Lovecraft: 56.10%
- Herman Melville: 19.54%
- Jane Austen: 33.89%
- Lewis Carroll: 95.12%
- Mark Twain: 59.75%
- Mary Shelley: 55.25%
- Nathaniel Hawthorne: 7.72%
- Oscar Wilde: 23.44%
- Robert Louis Stevenson: 86.73%
- Rudyard Kipling: 71.60%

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