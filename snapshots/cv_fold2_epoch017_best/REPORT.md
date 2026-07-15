# Training snapshot: cv_fold2_epoch017_best

- Epoch: 17
- Train loss: 0.0009
- Val loss: 0.2207
- Val accuracy: 95.00%
- Held-out dev accuracy: 38.79%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 97.46%
- Bram Stoker: 91.34%
- Charles Dickens: 100.00%
- Charlotte Brontë: 94.67%
- H.G. Wells: 86.11%
- H.P. Lovecraft: 97.73%
- Herman Melville: 89.04%
- Jane Austen: 98.65%
- Lewis Carroll: 100.00%
- Mark Twain: 97.22%
- Mary Shelley: 90.41%
- Nathaniel Hawthorne: 100.00%
- Oscar Wilde: 96.30%
- Robert Louis Stevenson: 82.61%
- Rudyard Kipling: 100.00%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 79.88%
- Bram Stoker: 20.14%
- Charles Dickens: 68.89%
- Charlotte Brontë: 4.12%
- H.G. Wells: 27.55%
- H.P. Lovecraft: 75.82%
- Herman Melville: 1.71%
- Jane Austen: 33.06%
- Lewis Carroll: 96.75%
- Mark Twain: 60.30%
- Mary Shelley: 15.47%
- Nathaniel Hawthorne: 37.94%
- Oscar Wilde: 18.75%
- Robert Louis Stevenson: 48.35%
- Rudyard Kipling: 8.67%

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