# Training snapshot: cv_fold1_epoch020_final

- Epoch: 20
- Train loss: 0.0121
- Val loss: 0.3657
- Val accuracy: 92.35%
- Held-out dev accuracy: 57.46%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 95.35%
- Bram Stoker: 90.77%
- Charles Dickens: 96.09%
- Charlotte Brontë: 96.15%
- H.G. Wells: 38.71%
- H.P. Lovecraft: 97.67%
- Herman Melville: 98.61%
- Jane Austen: 95.83%
- Lewis Carroll: 100.00%
- Mark Twain: 92.41%
- Mary Shelley: 94.52%
- Nathaniel Hawthorne: 95.95%
- Oscar Wilde: 75.00%
- Robert Louis Stevenson: 87.76%
- Rudyard Kipling: 95.38%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 87.22%
- Bram Stoker: 18.02%
- Charles Dickens: 86.82%
- Charlotte Brontë: 74.68%
- H.G. Wells: 7.56%
- H.P. Lovecraft: 64.29%
- Herman Melville: 25.20%
- Jane Austen: 63.11%
- Lewis Carroll: 97.56%
- Mark Twain: 51.27%
- Mary Shelley: 16.02%
- Nathaniel Hawthorne: 4.18%
- Oscar Wilde: 1.33%
- Robert Louis Stevenson: 68.52%
- Rudyard Kipling: 72.76%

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