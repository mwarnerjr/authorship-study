# Training snapshot: delex_v1_epoch003_best

- Epoch: 3
- Train loss: 0.6220
- Val loss: 0.5697
- Val accuracy: 82.40%
- Held-out dev accuracy: 35.86%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 86.67%
- Bram Stoker: 73.79%
- Charles Dickens: 70.69%
- Charlotte Brontë: 84.62%
- H.G. Wells: 66.67%
- H.P. Lovecraft: 85.37%
- Herman Melville: 88.89%
- Jane Austen: 87.01%
- Lewis Carroll: 76.60%
- Mark Twain: 88.75%
- Mary Shelley: 86.11%
- Nathaniel Hawthorne: 90.28%
- Oscar Wilde: 82.14%
- Robert Louis Stevenson: 78.57%
- Rudyard Kipling: 90.57%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 91.63%
- Bram Stoker: 31.98%
- Charles Dickens: 36.75%
- Charlotte Brontë: 0.98%
- H.G. Wells: 49.42%
- H.P. Lovecraft: 56.10%
- Herman Melville: 17.70%
- Jane Austen: 14.95%
- Lewis Carroll: 52.85%
- Mark Twain: 77.54%
- Mary Shelley: 16.57%
- Nathaniel Hawthorne: 4.50%
- Oscar Wilde: 7.81%
- Robert Louis Stevenson: 73.15%
- Rudyard Kipling: 82.88%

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