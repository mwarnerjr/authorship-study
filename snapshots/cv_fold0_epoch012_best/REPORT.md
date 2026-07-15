# Training snapshot: cv_fold0_epoch012_best

- Epoch: 12
- Train loss: 0.0333
- Val loss: 0.3532
- Val accuracy: 91.42%
- Held-out dev accuracy: 47.97%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 94.19%
- Bram Stoker: 96.30%
- Charles Dickens: 76.23%
- Charlotte Brontë: 92.50%
- H.G. Wells: 100.00%
- H.P. Lovecraft: 100.00%
- Herman Melville: 93.15%
- Jane Austen: 100.00%
- Lewis Carroll: 81.82%
- Mark Twain: 90.91%
- Mary Shelley: 88.57%
- Nathaniel Hawthorne: 88.89%
- Oscar Wilde: 85.53%
- Robert Louis Stevenson: 95.52%
- Rudyard Kipling: 98.48%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 90.00%
- Bram Stoker: 33.39%
- Charles Dickens: 36.01%
- Charlotte Brontë: 75.97%
- H.G. Wells: 57.33%
- H.P. Lovecraft: 87.80%
- Herman Melville: 11.03%
- Jane Austen: 46.18%
- Lewis Carroll: 88.89%
- Mark Twain: 3.30%
- Mary Shelley: 7.18%
- Nathaniel Hawthorne: 75.68%
- Oscar Wilde: 9.38%
- Robert Louis Stevenson: 68.32%
- Rudyard Kipling: 80.79%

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