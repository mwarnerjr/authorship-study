# Training snapshot: cv_fold1_epoch002_best

- Epoch: 2
- Train loss: 0.9743
- Val loss: 0.8512
- Val accuracy: 70.63%
- Held-out dev accuracy: 44.00%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 96.51%
- Bram Stoker: 86.92%
- Charles Dickens: 59.38%
- Charlotte Brontë: 60.26%
- H.G. Wells: 48.39%
- H.P. Lovecraft: 90.70%
- Herman Melville: 36.11%
- Jane Austen: 87.50%
- Lewis Carroll: 65.71%
- Mark Twain: 78.48%
- Mary Shelley: 78.08%
- Nathaniel Hawthorne: 52.70%
- Oscar Wilde: 36.36%
- Robert Louis Stevenson: 69.39%
- Rudyard Kipling: 84.62%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 88.21%
- Bram Stoker: 29.73%
- Charles Dickens: 54.38%
- Charlotte Brontë: 52.67%
- H.G. Wells: 33.72%
- H.P. Lovecraft: 94.29%
- Herman Melville: 5.46%
- Jane Austen: 42.54%
- Lewis Carroll: 91.87%
- Mark Twain: 48.09%
- Mary Shelley: 3.31%
- Nathaniel Hawthorne: 0.32%
- Oscar Wilde: 0.44%
- Robert Louis Stevenson: 78.40%
- Rudyard Kipling: 73.15%

## Hyperparameters
```json
{
  "data": {
    "authors_config": "cv_runs_stoker_aug_neural5/fold1/authors.yaml",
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