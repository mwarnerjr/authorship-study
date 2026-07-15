# Training snapshot: cv_fold0_epoch004_best

- Epoch: 4
- Train loss: 0.3795
- Val loss: 0.3992
- Val accuracy: 86.39%
- Held-out dev accuracy: 46.98%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 95.35%
- Bram Stoker: 89.81%
- Charles Dickens: 84.43%
- Charlotte Brontë: 81.25%
- H.G. Wells: 82.35%
- H.P. Lovecraft: 97.78%
- Herman Melville: 87.67%
- Jane Austen: 87.01%
- Lewis Carroll: 72.73%
- Mark Twain: 83.12%
- Mary Shelley: 77.14%
- Nathaniel Hawthorne: 93.83%
- Oscar Wilde: 80.26%
- Robert Louis Stevenson: 91.04%
- Rudyard Kipling: 84.85%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 86.49%
- Bram Stoker: 26.77%
- Charles Dickens: 57.22%
- Charlotte Brontë: 73.97%
- H.G. Wells: 71.12%
- H.P. Lovecraft: 75.61%
- Herman Melville: 3.22%
- Jane Austen: 35.88%
- Lewis Carroll: 94.44%
- Mark Twain: 6.59%
- Mary Shelley: 3.87%
- Nathaniel Hawthorne: 86.02%
- Oscar Wilde: 12.50%
- Robert Louis Stevenson: 26.73%
- Rudyard Kipling: 49.26%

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