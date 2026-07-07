# Training snapshot: full_run_v2_epoch005_best

- Epoch: 5
- Train loss: 0.1211
- Val loss: 0.2102
- Val accuracy: 93.53%
- Held-out test accuracy: 41.28%

## Per-author validation accuracy
- Arthur Conan Doyle: 96.46%
- Bram Stoker: 92.97%
- Charles Dickens: 97.54%
- Charlotte Brontë: 93.89%
- Edgar Allan Poe: 78.12%
- H.G. Wells: 78.26%
- H.P. Lovecraft: 86.21%
- Herman Melville: 92.03%
- Jane Austen: 97.71%
- Lewis Carroll: 97.87%
- Mark Twain: 95.10%
- Mary Shelley: 93.81%
- Nathaniel Hawthorne: 86.62%
- Oscar Wilde: 97.96%
- Robert Louis Stevenson: 81.97%

## Per-author held-out test accuracy
- Arthur Conan Doyle: 98.68%
- Bram Stoker: 37.84%
- Charles Dickens: 68.19%
- Charlotte Brontë: 2.39%
- Edgar Allan Poe: 0.00%
- H.G. Wells: 48.26%
- H.P. Lovecraft: 68.29%
- Herman Melville: 8.97%
- Jane Austen: 41.53%
- Lewis Carroll: 96.75%
- Mark Twain: 67.80%
- Mary Shelley: 41.99%
- Nathaniel Hawthorne: 2.57%
- Oscar Wilde: 10.94%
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