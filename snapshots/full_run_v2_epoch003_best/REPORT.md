# Training snapshot: full_run_v2_epoch003_best

- Epoch: 3
- Train loss: 0.2905
- Val loss: 0.3191
- Val accuracy: 89.29%
- Held-out test accuracy: 40.40%

## Per-author validation accuracy
- Arthur Conan Doyle: 88.50%
- Bram Stoker: 84.86%
- Charles Dickens: 97.32%
- Charlotte Brontë: 80.00%
- Edgar Allan Poe: 71.88%
- H.G. Wells: 84.78%
- H.P. Lovecraft: 86.21%
- Herman Melville: 85.51%
- Jane Austen: 92.37%
- Lewis Carroll: 82.98%
- Mark Twain: 95.80%
- Mary Shelley: 90.72%
- Nathaniel Hawthorne: 89.44%
- Oscar Wilde: 75.51%
- Robert Louis Stevenson: 86.89%

## Per-author held-out test accuracy
- Arthur Conan Doyle: 92.51%
- Bram Stoker: 13.06%
- Charles Dickens: 71.12%
- Charlotte Brontë: 1.41%
- Edgar Allan Poe: 0.00%
- H.G. Wells: 63.37%
- H.P. Lovecraft: 75.61%
- Herman Melville: 5.52%
- Jane Austen: 30.56%
- Lewis Carroll: 89.43%
- Mark Twain: 80.51%
- Mary Shelley: 28.18%
- Nathaniel Hawthorne: 7.07%
- Oscar Wilde: 1.56%
- Robert Louis Stevenson: 91.67%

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