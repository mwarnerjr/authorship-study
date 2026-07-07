# Training snapshot: full_run_v2_epoch001_best

- Epoch: 1
- Train loss: 1.4000
- Val loss: 0.7753
- Val accuracy: 73.75%
- Held-out test accuracy: 29.03%

## Per-author validation accuracy
- Arthur Conan Doyle: 75.22%
- Bram Stoker: 71.35%
- Charles Dickens: 83.45%
- Charlotte Brontë: 98.33%
- Edgar Allan Poe: 31.25%
- H.G. Wells: 19.57%
- H.P. Lovecraft: 31.03%
- Herman Melville: 79.71%
- Jane Austen: 89.31%
- Lewis Carroll: 89.36%
- Mark Twain: 73.43%
- Mary Shelley: 52.58%
- Nathaniel Hawthorne: 72.54%
- Oscar Wilde: 26.53%
- Robert Louis Stevenson: 34.43%

## Per-author held-out test accuracy
- Arthur Conan Doyle: 88.99%
- Bram Stoker: 36.49%
- Charles Dickens: 48.08%
- Charlotte Brontë: 3.15%
- Edgar Allan Poe: 0.00%
- H.G. Wells: 7.56%
- H.P. Lovecraft: 17.07%
- Herman Melville: 7.82%
- Jane Austen: 54.82%
- Lewis Carroll: 91.87%
- Mark Twain: 32.84%
- Mary Shelley: 2.76%
- Nathaniel Hawthorne: 5.47%
- Oscar Wilde: 0.00%
- Robert Louis Stevenson: 55.25%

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