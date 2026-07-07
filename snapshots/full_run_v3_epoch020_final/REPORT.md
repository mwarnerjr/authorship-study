# Training snapshot: full_run_v3_epoch020_final

- Epoch: 20
- Train loss: 0.0355
- Val loss: 0.2484
- Val accuracy: 94.25%
- Held-out test accuracy: 45.38%

## Per-author validation accuracy
- Arthur Conan Doyle: 94.59%
- Bram Stoker: 91.67%
- Charles Dickens: 97.94%
- Charlotte Brontë: 97.69%
- H.G. Wells: 88.00%
- H.P. Lovecraft: 89.29%
- Herman Melville: 83.80%
- Jane Austen: 96.62%
- Lewis Carroll: 91.49%
- Mark Twain: 95.10%
- Mary Shelley: 93.75%
- Nathaniel Hawthorne: 94.20%
- Oscar Wilde: 93.10%
- Robert Louis Stevenson: 93.85%
- Rudyard Kipling: 93.75%

## Per-author held-out test accuracy
- Arthur Conan Doyle: 95.59%
- Bram Stoker: 40.99%
- Charles Dickens: 66.73%
- Charlotte Brontë: 3.47%
- H.G. Wells: 59.30%
- H.P. Lovecraft: 73.17%
- Herman Melville: 6.44%
- Jane Austen: 39.87%
- Lewis Carroll: 95.93%
- Mark Twain: 87.92%
- Mary Shelley: 37.02%
- Nathaniel Hawthorne: 16.40%
- Oscar Wilde: 15.62%
- Robert Louis Stevenson: 79.63%
- Rudyard Kipling: 71.21%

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