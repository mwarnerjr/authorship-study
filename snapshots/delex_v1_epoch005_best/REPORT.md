# Training snapshot: delex_v1_epoch005_best

- Epoch: 5
- Train loss: 0.3032
- Val loss: 0.4602
- Val accuracy: 85.67%
- Held-out dev accuracy: 39.94%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 83.81%
- Bram Stoker: 73.79%
- Charles Dickens: 84.48%
- Charlotte Brontë: 91.03%
- H.G. Wells: 68.89%
- H.P. Lovecraft: 97.56%
- Herman Melville: 92.59%
- Jane Austen: 89.61%
- Lewis Carroll: 85.11%
- Mark Twain: 93.75%
- Mary Shelley: 75.00%
- Nathaniel Hawthorne: 93.06%
- Oscar Wilde: 80.36%
- Robert Louis Stevenson: 80.95%
- Rudyard Kipling: 98.11%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 92.07%
- Bram Stoker: 9.91%
- Charles Dickens: 55.76%
- Charlotte Brontë: 0.98%
- H.G. Wells: 46.51%
- H.P. Lovecraft: 85.37%
- Herman Melville: 34.25%
- Jane Austen: 53.16%
- Lewis Carroll: 73.17%
- Mark Twain: 69.28%
- Mary Shelley: 14.92%
- Nathaniel Hawthorne: 3.86%
- Oscar Wilde: 6.25%
- Robert Louis Stevenson: 69.14%
- Rudyard Kipling: 71.60%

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