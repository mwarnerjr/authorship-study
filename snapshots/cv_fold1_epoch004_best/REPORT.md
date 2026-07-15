# Training snapshot: cv_fold1_epoch004_best

- Epoch: 4
- Train loss: 0.2907
- Val loss: 0.4744
- Val accuracy: 84.42%
- Held-out dev accuracy: 56.07%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 96.51%
- Bram Stoker: 78.46%
- Charles Dickens: 96.09%
- Charlotte Brontë: 78.21%
- H.G. Wells: 45.16%
- H.P. Lovecraft: 90.70%
- Herman Melville: 98.61%
- Jane Austen: 87.50%
- Lewis Carroll: 91.43%
- Mark Twain: 88.61%
- Mary Shelley: 67.12%
- Nathaniel Hawthorne: 75.68%
- Oscar Wilde: 81.82%
- Robert Louis Stevenson: 75.51%
- Rudyard Kipling: 89.23%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 91.65%
- Bram Stoker: 9.01%
- Charles Dickens: 92.75%
- Charlotte Brontë: 60.31%
- H.G. Wells: 36.05%
- H.P. Lovecraft: 77.14%
- Herman Melville: 37.28%
- Jane Austen: 21.82%
- Lewis Carroll: 95.12%
- Mark Twain: 64.83%
- Mary Shelley: 3.87%
- Nathaniel Hawthorne: 0.00%
- Oscar Wilde: 17.33%
- Robert Louis Stevenson: 62.04%
- Rudyard Kipling: 72.37%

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