# Training snapshot: full_run_v2_epoch015_best

- Epoch: 15
- Train loss: 0.0428
- Val loss: 0.1845
- Val accuracy: 95.98%
- Held-out test accuracy: 40.57%

## Per-author validation accuracy
- Arthur Conan Doyle: 92.04%
- Bram Stoker: 97.30%
- Charles Dickens: 98.66%
- Charlotte Brontë: 97.22%
- Edgar Allan Poe: 81.25%
- H.G. Wells: 91.30%
- H.P. Lovecraft: 93.10%
- Herman Melville: 92.75%
- Jane Austen: 98.47%
- Lewis Carroll: 97.87%
- Mark Twain: 96.50%
- Mary Shelley: 95.88%
- Nathaniel Hawthorne: 92.25%
- Oscar Wilde: 97.96%
- Robert Louis Stevenson: 95.08%

## Per-author held-out test accuracy
- Arthur Conan Doyle: 89.87%
- Bram Stoker: 28.38%
- Charles Dickens: 55.76%
- Charlotte Brontë: 3.25%
- Edgar Allan Poe: 0.00%
- H.G. Wells: 63.95%
- H.P. Lovecraft: 78.05%
- Herman Melville: 7.82%
- Jane Austen: 48.50%
- Lewis Carroll: 97.56%
- Mark Twain: 64.83%
- Mary Shelley: 53.59%
- Nathaniel Hawthorne: 4.18%
- Oscar Wilde: 26.56%
- Robert Louis Stevenson: 88.89%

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
  "git_commit": "809ca8f4397dcff7ae7041a26dc9bf81156e8aaf",
  "platform": "Linux-5.15.0-185-generic-x86_64-with-glibc2.35",
  "python_version": "3.10.12",
  "torch_version": "2.3.1+rocm5.7"
}
```