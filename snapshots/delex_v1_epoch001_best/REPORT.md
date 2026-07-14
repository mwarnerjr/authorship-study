# Training snapshot: delex_v1_epoch001_best

- Epoch: 1
- Train loss: 1.7210
- Val loss: 1.0844
- Val accuracy: 62.73%
- Held-out dev accuracy: 24.79%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 54.29%
- Bram Stoker: 51.46%
- Charles Dickens: 62.93%
- Charlotte Brontë: 73.08%
- H.G. Wells: 20.00%
- H.P. Lovecraft: 60.98%
- Herman Melville: 87.65%
- Jane Austen: 80.52%
- Lewis Carroll: 80.85%
- Mark Twain: 71.25%
- Mary Shelley: 81.94%
- Nathaniel Hawthorne: 70.83%
- Oscar Wilde: 39.29%
- Robert Louis Stevenson: 21.43%
- Rudyard Kipling: 50.94%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 63.88%
- Bram Stoker: 3.60%
- Charles Dickens: 40.59%
- Charlotte Brontë: 0.76%
- H.G. Wells: 5.23%
- H.P. Lovecraft: 36.59%
- Herman Melville: 26.67%
- Jane Austen: 3.99%
- Lewis Carroll: 73.98%
- Mark Twain: 73.73%
- Mary Shelley: 26.52%
- Nathaniel Hawthorne: 3.22%
- Oscar Wilde: 0.00%
- Robert Louis Stevenson: 18.52%
- Rudyard Kipling: 19.07%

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