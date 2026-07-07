# Training snapshot: full_run_v2_epoch002_best

- Epoch: 2
- Train loss: 0.5709
- Val loss: 0.3587
- Val accuracy: 87.93%
- Held-out test accuracy: 37.37%

## Per-author validation accuracy
- Arthur Conan Doyle: 82.30%
- Bram Stoker: 77.30%
- Charles Dickens: 97.54%
- Charlotte Brontë: 93.89%
- Edgar Allan Poe: 56.25%
- H.G. Wells: 69.57%
- H.P. Lovecraft: 48.28%
- Herman Melville: 91.30%
- Jane Austen: 93.13%
- Lewis Carroll: 89.36%
- Mark Twain: 95.10%
- Mary Shelley: 86.60%
- Nathaniel Hawthorne: 76.06%
- Oscar Wilde: 93.88%
- Robert Louis Stevenson: 80.33%

## Per-author held-out test accuracy
- Arthur Conan Doyle: 84.58%
- Bram Stoker: 14.41%
- Charles Dickens: 68.56%
- Charlotte Brontë: 4.34%
- Edgar Allan Poe: 0.00%
- H.G. Wells: 53.49%
- H.P. Lovecraft: 39.02%
- Herman Melville: 7.82%
- Jane Austen: 30.90%
- Lewis Carroll: 91.87%
- Mark Twain: 66.95%
- Mary Shelley: 19.89%
- Nathaniel Hawthorne: 1.61%
- Oscar Wilde: 18.75%
- Robert Louis Stevenson: 83.33%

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