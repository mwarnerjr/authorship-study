# Training snapshot: full_run_v3_epoch007_best

- Epoch: 7
- Train loss: 0.0628
- Val loss: 0.2258
- Val accuracy: 94.15%
- Held-out test accuracy: 38.75%

## Per-author validation accuracy
- Arthur Conan Doyle: 93.69%
- Bram Stoker: 98.33%
- Charles Dickens: 93.59%
- Charlotte Brontë: 96.53%
- H.G. Wells: 98.00%
- H.P. Lovecraft: 92.86%
- Herman Melville: 89.44%
- Jane Austen: 93.92%
- Lewis Carroll: 97.87%
- Mark Twain: 88.11%
- Mary Shelley: 96.88%
- Nathaniel Hawthorne: 96.38%
- Oscar Wilde: 94.83%
- Robert Louis Stevenson: 90.77%
- Rudyard Kipling: 93.75%

## Per-author held-out test accuracy
- Arthur Conan Doyle: 89.87%
- Bram Stoker: 59.46%
- Charles Dickens: 42.05%
- Charlotte Brontë: 2.28%
- H.G. Wells: 61.63%
- H.P. Lovecraft: 80.49%
- Herman Melville: 11.95%
- Jane Austen: 29.57%
- Lewis Carroll: 98.37%
- Mark Twain: 51.06%
- Mary Shelley: 35.91%
- Nathaniel Hawthorne: 6.43%
- Oscar Wilde: 20.31%
- Robert Louis Stevenson: 80.86%
- Rudyard Kipling: 75.10%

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