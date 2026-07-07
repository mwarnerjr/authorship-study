# Training snapshot: full_run_v2_epoch010_periodic

- Epoch: 10
- Train loss: 0.0490
- Val loss: 0.2938
- Val accuracy: 93.10%
- Held-out test accuracy: 41.78%

## Per-author validation accuracy
- Arthur Conan Doyle: 84.07%
- Bram Stoker: 92.97%
- Charles Dickens: 96.20%
- Charlotte Brontë: 97.78%
- Edgar Allan Poe: 87.50%
- H.G. Wells: 78.26%
- H.P. Lovecraft: 89.66%
- Herman Melville: 97.10%
- Jane Austen: 98.47%
- Lewis Carroll: 87.23%
- Mark Twain: 96.50%
- Mary Shelley: 91.75%
- Nathaniel Hawthorne: 81.69%
- Oscar Wilde: 93.88%
- Robert Louis Stevenson: 93.44%

## Per-author held-out test accuracy
- Arthur Conan Doyle: 85.46%
- Bram Stoker: 16.22%
- Charles Dickens: 64.90%
- Charlotte Brontë: 4.99%
- Edgar Allan Poe: 0.00%
- H.G. Wells: 35.47%
- H.P. Lovecraft: 53.66%
- Herman Melville: 17.93%
- Jane Austen: 53.16%
- Lewis Carroll: 95.93%
- Mark Twain: 78.18%
- Mary Shelley: 28.73%
- Nathaniel Hawthorne: 1.93%
- Oscar Wilde: 23.44%
- Robert Louis Stevenson: 94.44%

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