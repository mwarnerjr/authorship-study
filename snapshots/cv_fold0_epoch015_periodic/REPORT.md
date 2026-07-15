# Training snapshot: cv_fold0_epoch015_periodic

- Epoch: 15
- Train loss: 0.0291
- Val loss: 0.3169
- Val accuracy: 90.96%
- Held-out dev accuracy: 44.58%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 94.19%
- Bram Stoker: 93.52%
- Charles Dickens: 94.26%
- Charlotte Brontë: 87.50%
- H.G. Wells: 97.06%
- H.P. Lovecraft: 100.00%
- Herman Melville: 80.82%
- Jane Austen: 89.61%
- Lewis Carroll: 87.88%
- Mark Twain: 81.82%
- Mary Shelley: 95.71%
- Nathaniel Hawthorne: 93.83%
- Oscar Wilde: 94.74%
- Robert Louis Stevenson: 80.60%
- Rudyard Kipling: 93.94%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 86.22%
- Bram Stoker: 30.71%
- Charles Dickens: 60.88%
- Charlotte Brontë: 59.68%
- H.G. Wells: 53.02%
- H.P. Lovecraft: 73.17%
- Herman Melville: 1.61%
- Jane Austen: 8.31%
- Lewis Carroll: 94.44%
- Mark Twain: 5.49%
- Mary Shelley: 37.02%
- Nathaniel Hawthorne: 77.51%
- Oscar Wilde: 21.88%
- Robert Louis Stevenson: 24.75%
- Rudyard Kipling: 74.38%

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