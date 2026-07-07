# Training snapshot: full_run_v3_epoch005_best

- Epoch: 5
- Train loss: 0.1176
- Val loss: 0.2663
- Val accuracy: 92.09%
- Held-out test accuracy: 41.73%

## Per-author validation accuracy
- Arthur Conan Doyle: 83.78%
- Bram Stoker: 92.22%
- Charles Dickens: 93.14%
- Charlotte Brontë: 99.42%
- H.G. Wells: 84.00%
- H.P. Lovecraft: 89.29%
- Herman Melville: 86.62%
- Jane Austen: 99.32%
- Lewis Carroll: 97.87%
- Mark Twain: 88.81%
- Mary Shelley: 89.58%
- Nathaniel Hawthorne: 92.03%
- Oscar Wilde: 89.66%
- Robert Louis Stevenson: 92.31%
- Rudyard Kipling: 91.25%

## Per-author held-out test accuracy
- Arthur Conan Doyle: 85.02%
- Bram Stoker: 34.23%
- Charles Dickens: 48.63%
- Charlotte Brontë: 9.44%
- H.G. Wells: 52.33%
- H.P. Lovecraft: 78.05%
- Herman Melville: 8.05%
- Jane Austen: 73.42%
- Lewis Carroll: 91.06%
- Mark Twain: 47.88%
- Mary Shelley: 31.49%
- Nathaniel Hawthorne: 6.75%
- Oscar Wilde: 7.81%
- Robert Louis Stevenson: 86.73%
- Rudyard Kipling: 84.44%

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