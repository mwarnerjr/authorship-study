# Training snapshot: cv_fold1_epoch007_best

- Epoch: 7
- Train loss: 0.0735
- Val loss: 0.3494
- Val accuracy: 89.80%
- Held-out dev accuracy: 58.26%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 96.51%
- Bram Stoker: 86.92%
- Charles Dickens: 90.62%
- Charlotte Brontë: 94.87%
- H.G. Wells: 74.19%
- H.P. Lovecraft: 97.67%
- Herman Melville: 93.06%
- Jane Austen: 95.83%
- Lewis Carroll: 91.43%
- Mark Twain: 94.94%
- Mary Shelley: 79.45%
- Nathaniel Hawthorne: 68.92%
- Oscar Wilde: 93.18%
- Robert Louis Stevenson: 89.80%
- Rudyard Kipling: 96.92%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 87.96%
- Bram Stoker: 15.32%
- Charles Dickens: 85.09%
- Charlotte Brontë: 76.59%
- H.G. Wells: 37.21%
- H.P. Lovecraft: 82.86%
- Herman Melville: 16.26%
- Jane Austen: 39.72%
- Lewis Carroll: 95.93%
- Mark Twain: 77.12%
- Mary Shelley: 2.76%
- Nathaniel Hawthorne: 0.96%
- Oscar Wilde: 29.78%
- Robert Louis Stevenson: 85.49%
- Rudyard Kipling: 81.32%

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