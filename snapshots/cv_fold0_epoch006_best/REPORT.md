# Training snapshot: cv_fold0_epoch006_best

- Epoch: 6
- Train loss: 0.1452
- Val loss: 0.3513
- Val accuracy: 88.58%
- Held-out dev accuracy: 49.02%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 77.91%
- Bram Stoker: 92.59%
- Charles Dickens: 90.98%
- Charlotte Brontë: 90.00%
- H.G. Wells: 85.29%
- H.P. Lovecraft: 86.67%
- Herman Melville: 95.89%
- Jane Austen: 83.12%
- Lewis Carroll: 84.85%
- Mark Twain: 79.22%
- Mary Shelley: 98.57%
- Nathaniel Hawthorne: 88.89%
- Oscar Wilde: 88.16%
- Robert Louis Stevenson: 86.57%
- Rudyard Kipling: 95.45%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 71.62%
- Bram Stoker: 34.49%
- Charles Dickens: 58.50%
- Charlotte Brontë: 89.59%
- H.G. Wells: 55.60%
- H.P. Lovecraft: 60.98%
- Herman Melville: 11.03%
- Jane Austen: 26.58%
- Lewis Carroll: 93.52%
- Mark Twain: 3.52%
- Mary Shelley: 27.62%
- Nathaniel Hawthorne: 66.26%
- Oscar Wilde: 6.25%
- Robert Louis Stevenson: 17.82%
- Rudyard Kipling: 81.28%

## Hyperparameters
```json
{
  "data": {
    "authors_config": "cv_runs_stoker_aug_neural5/fold0/authors.yaml",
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