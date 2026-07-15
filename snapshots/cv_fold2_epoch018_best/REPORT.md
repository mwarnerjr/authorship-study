# Training snapshot: cv_fold2_epoch018_best

- Epoch: 18
- Train loss: 0.0004
- Val loss: 0.1945
- Val accuracy: 95.29%
- Held-out dev accuracy: 36.98%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 97.46%
- Bram Stoker: 92.91%
- Charles Dickens: 97.41%
- Charlotte Brontë: 93.33%
- H.G. Wells: 86.11%
- H.P. Lovecraft: 97.73%
- Herman Melville: 87.67%
- Jane Austen: 98.65%
- Lewis Carroll: 100.00%
- Mark Twain: 97.22%
- Mary Shelley: 93.15%
- Nathaniel Hawthorne: 100.00%
- Oscar Wilde: 100.00%
- Robert Louis Stevenson: 86.96%
- Rudyard Kipling: 100.00%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 81.66%
- Bram Stoker: 26.86%
- Charles Dickens: 59.11%
- Charlotte Brontë: 4.12%
- H.G. Wells: 33.67%
- H.P. Lovecraft: 79.74%
- Herman Melville: 1.95%
- Jane Austen: 33.67%
- Lewis Carroll: 96.75%
- Mark Twain: 63.82%
- Mary Shelley: 14.92%
- Nathaniel Hawthorne: 24.65%
- Oscar Wilde: 26.56%
- Robert Louis Stevenson: 52.41%
- Rudyard Kipling: 8.90%

## Hyperparameters
```json
{
  "data": {
    "authors_config": "cv_runs_stoker_aug_neural5/fold2/authors.yaml",
    "chunk_size_tokens": 300,
    "max_excerpts_per_work": 400,
    "max_vocab_size": 20000,
    "processed_dir": "data/processed",
    "val_fraction": 0.1
  },
  "delexicalize": false,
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
  "shortcut_vocab_size": 0,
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
  "git_commit": "b25d846ffc714bee911577c0939125e06f63e7cd",
  "platform": "Linux-5.15.0-185-generic-x86_64-with-glibc2.35",
  "python_version": "3.10.12",
  "torch_version": "2.3.1+rocm5.7"
}
```