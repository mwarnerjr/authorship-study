# Training snapshot: cv_fold1_epoch009_best

- Epoch: 9
- Train loss: 0.0678
- Val loss: 0.2960
- Val accuracy: 90.93%
- Held-out dev accuracy: 57.49%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 96.51%
- Bram Stoker: 89.23%
- Charles Dickens: 89.84%
- Charlotte Brontë: 98.72%
- H.G. Wells: 77.42%
- H.P. Lovecraft: 90.70%
- Herman Melville: 98.61%
- Jane Austen: 95.83%
- Lewis Carroll: 94.29%
- Mark Twain: 89.87%
- Mary Shelley: 76.71%
- Nathaniel Hawthorne: 94.59%
- Oscar Wilde: 81.82%
- Robert Louis Stevenson: 77.55%
- Rudyard Kipling: 100.00%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 91.89%
- Bram Stoker: 8.56%
- Charles Dickens: 74.19%
- Charlotte Brontë: 75.57%
- H.G. Wells: 41.28%
- H.P. Lovecraft: 77.14%
- Herman Melville: 24.51%
- Jane Austen: 57.61%
- Lewis Carroll: 96.75%
- Mark Twain: 67.58%
- Mary Shelley: 5.52%
- Nathaniel Hawthorne: 5.47%
- Oscar Wilde: 24.00%
- Robert Louis Stevenson: 73.46%
- Rudyard Kipling: 82.88%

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