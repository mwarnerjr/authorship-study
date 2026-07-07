# Training snapshot: full_run_v2_epoch011_best

- Epoch: 11
- Train loss: 0.0382
- Val loss: 0.2487
- Val accuracy: 93.86%
- Held-out test accuracy: 39.67%

## Per-author validation accuracy
- Arthur Conan Doyle: 92.04%
- Bram Stoker: 92.97%
- Charles Dickens: 97.54%
- Charlotte Brontë: 97.78%
- Edgar Allan Poe: 59.38%
- H.G. Wells: 78.26%
- H.P. Lovecraft: 93.10%
- Herman Melville: 89.13%
- Jane Austen: 100.00%
- Lewis Carroll: 95.74%
- Mark Twain: 96.50%
- Mary Shelley: 85.57%
- Nathaniel Hawthorne: 94.37%
- Oscar Wilde: 97.96%
- Robert Louis Stevenson: 90.16%

## Per-author held-out test accuracy
- Arthur Conan Doyle: 81.50%
- Bram Stoker: 13.96%
- Charles Dickens: 61.06%
- Charlotte Brontë: 3.25%
- Edgar Allan Poe: 0.00%
- H.G. Wells: 47.09%
- H.P. Lovecraft: 92.68%
- Herman Melville: 6.90%
- Jane Austen: 64.78%
- Lewis Carroll: 97.56%
- Mark Twain: 67.37%
- Mary Shelley: 19.34%
- Nathaniel Hawthorne: 12.54%
- Oscar Wilde: 29.69%
- Robert Louis Stevenson: 83.64%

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