# Training snapshot: full_run_epoch002_best

- Epoch: 2
- Train loss: 0.5970
- Val loss: 0.5139
- Val accuracy: 82.02%
- Held-out test accuracy: 35.49%

## Per-author validation accuracy
- Arthur Conan Doyle: 79.81%
- Bram Stoker: 88.54%
- Charles Dickens: 96.07%
- Charlotte Brontë: 85.71%
- Edgar Allan Poe: 0.00%
- H.G. Wells: 27.08%
- H.P. Lovecraft: 58.97%
- Herman Melville: 76.09%
- Jane Austen: 97.69%
- Lewis Carroll: 60.00%
- Mark Twain: 91.16%
- Mary Shelley: 81.43%
- Nathaniel Hawthorne: 70.50%
- Oscar Wilde: 82.46%
- Robert Louis Stevenson: 30.12%

## Per-author held-out test accuracy
- Arthur Conan Doyle: 84.58%
- Bram Stoker: 35.59%
- Charles Dickens: 78.24%
- Charlotte Brontë: 1.30%
- Edgar Allan Poe: 0.00%
- H.G. Wells: 31.98%
- H.P. Lovecraft: 58.54%
- Herman Melville: 4.60%
- Jane Austen: 57.48%
- Lewis Carroll: 72.36%
- Mark Twain: 62.29%
- Mary Shelley: 19.89%
- Nathaniel Hawthorne: 3.54%
- Oscar Wilde: 23.44%
- Robert Louis Stevenson: 35.80%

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
  "git_commit": null,
  "platform": "Linux-5.15.0-185-generic-x86_64-with-glibc2.35",
  "python_version": "3.10.12",
  "torch_version": "2.3.1+rocm5.7"
}
```