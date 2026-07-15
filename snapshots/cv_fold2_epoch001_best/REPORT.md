# Training snapshot: cv_fold2_epoch001_best

- Epoch: 1
- Train loss: 1.7156
- Val loss: 1.0447
- Val accuracy: 65.29%
- Held-out dev accuracy: 11.91%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 78.81%
- Bram Stoker: 55.12%
- Charles Dickens: 48.28%
- Charlotte Brontë: 68.00%
- H.G. Wells: 66.67%
- H.P. Lovecraft: 81.82%
- Herman Melville: 72.60%
- Jane Austen: 83.78%
- Lewis Carroll: 93.33%
- Mark Twain: 69.44%
- Mary Shelley: 71.23%
- Nathaniel Hawthorne: 75.41%
- Oscar Wilde: 64.81%
- Robert Louis Stevenson: 21.74%
- Rudyard Kipling: 31.71%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 54.44%
- Bram Stoker: 5.04%
- Charles Dickens: 11.20%
- Charlotte Brontë: 0.33%
- H.G. Wells: 34.18%
- H.P. Lovecraft: 63.40%
- Herman Melville: 3.66%
- Jane Austen: 2.03%
- Lewis Carroll: 81.30%
- Mark Twain: 21.94%
- Mary Shelley: 2.76%
- Nathaniel Hawthorne: 9.22%
- Oscar Wilde: 23.44%
- Robert Louis Stevenson: 2.78%
- Rudyard Kipling: 0.00%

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