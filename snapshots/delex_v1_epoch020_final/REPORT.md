# Training snapshot: delex_v1_epoch020_final

- Epoch: 20
- Train loss: 0.0391
- Val loss: 0.5189
- Val accuracy: 87.45%
- Held-out dev accuracy: 41.73%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 85.71%
- Bram Stoker: 79.61%
- Charles Dickens: 94.83%
- Charlotte Brontë: 97.44%
- H.G. Wells: 88.89%
- H.P. Lovecraft: 80.49%
- Herman Melville: 83.95%
- Jane Austen: 90.91%
- Lewis Carroll: 87.23%
- Mark Twain: 91.25%
- Mary Shelley: 76.39%
- Nathaniel Hawthorne: 94.44%
- Oscar Wilde: 85.71%
- Robert Louis Stevenson: 76.19%
- Rudyard Kipling: 90.57%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 86.34%
- Bram Stoker: 38.74%
- Charles Dickens: 67.82%
- Charlotte Brontë: 1.41%
- H.G. Wells: 71.51%
- H.P. Lovecraft: 70.73%
- Herman Melville: 5.75%
- Jane Austen: 45.51%
- Lewis Carroll: 86.99%
- Mark Twain: 62.29%
- Mary Shelley: 23.76%
- Nathaniel Hawthorne: 8.68%
- Oscar Wilde: 12.50%
- Robert Louis Stevenson: 76.54%
- Rudyard Kipling: 82.49%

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