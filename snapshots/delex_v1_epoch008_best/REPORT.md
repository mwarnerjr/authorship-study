# Training snapshot: delex_v1_epoch008_best

- Epoch: 8
- Train loss: 0.1299
- Val loss: 0.3982
- Val accuracy: 88.95%
- Held-out dev accuracy: 41.31%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 86.67%
- Bram Stoker: 93.20%
- Charles Dickens: 87.93%
- Charlotte Brontë: 94.87%
- H.G. Wells: 64.44%
- H.P. Lovecraft: 97.56%
- Herman Melville: 91.36%
- Jane Austen: 98.70%
- Lewis Carroll: 85.11%
- Mark Twain: 87.50%
- Mary Shelley: 95.83%
- Nathaniel Hawthorne: 87.50%
- Oscar Wilde: 87.50%
- Robert Louis Stevenson: 71.43%
- Rudyard Kipling: 88.68%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 90.31%
- Bram Stoker: 41.44%
- Charles Dickens: 66.91%
- Charlotte Brontë: 0.54%
- H.G. Wells: 41.86%
- H.P. Lovecraft: 60.98%
- Herman Melville: 23.91%
- Jane Austen: 61.13%
- Lewis Carroll: 76.42%
- Mark Twain: 50.00%
- Mary Shelley: 41.99%
- Nathaniel Hawthorne: 4.82%
- Oscar Wilde: 7.81%
- Robert Louis Stevenson: 70.99%
- Rudyard Kipling: 74.32%

## Hyperparameters
```json
{
  "data": {
    "authors_config": "configs/authors.yaml",
    "chunk_size_tokens": 300,
    "delexicalize": true,
    "delexicalize_exclude_top_n_global": 150,
    "delexicalize_min_count": 5,
    "delexicalize_top_k": 200,
    "max_excerpts_per_work": 400,
    "max_vocab_size": 20000,
    "processed_dir": "data/processed",
    "val_fraction": 0.1
  },
  "delexicalize": true,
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
  "shortcut_vocab_size": 2996,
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
  "git_commit": "75678d932bfa9f7ac79481dbe516b50b7491779a",
  "platform": "Linux-5.15.0-185-generic-x86_64-with-glibc2.35",
  "python_version": "3.10.12",
  "torch_version": "2.3.1+rocm5.7"
}
```