# Training snapshot: cv_fold0_epoch002_best

- Epoch: 2
- Train loss: 0.8178
- Val loss: 0.6464
- Val accuracy: 78.90%
- Held-out dev accuracy: 41.70%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 67.44%
- Bram Stoker: 74.07%
- Charles Dickens: 79.51%
- Charlotte Brontë: 61.25%
- H.G. Wells: 35.29%
- H.P. Lovecraft: 77.78%
- Herman Melville: 89.04%
- Jane Austen: 89.61%
- Lewis Carroll: 78.79%
- Mark Twain: 74.03%
- Mary Shelley: 94.29%
- Nathaniel Hawthorne: 79.01%
- Oscar Wilde: 94.74%
- Robert Louis Stevenson: 76.12%
- Rudyard Kipling: 95.45%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 65.14%
- Bram Stoker: 7.87%
- Charles Dickens: 50.27%
- Charlotte Brontë: 74.63%
- H.G. Wells: 30.60%
- H.P. Lovecraft: 68.29%
- Herman Melville: 15.17%
- Jane Austen: 51.83%
- Lewis Carroll: 69.44%
- Mark Twain: 10.11%
- Mary Shelley: 7.73%
- Nathaniel Hawthorne: 56.23%
- Oscar Wilde: 7.81%
- Robert Louis Stevenson: 36.63%
- Rudyard Kipling: 85.22%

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