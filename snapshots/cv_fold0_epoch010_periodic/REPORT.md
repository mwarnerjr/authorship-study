# Training snapshot: cv_fold0_epoch010_periodic

- Epoch: 10
- Train loss: 0.0521
- Val loss: 0.3486
- Val accuracy: 90.14%
- Held-out dev accuracy: 46.66%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 91.86%
- Bram Stoker: 97.22%
- Charles Dickens: 94.26%
- Charlotte Brontë: 86.25%
- H.G. Wells: 70.59%
- H.P. Lovecraft: 86.67%
- Herman Melville: 94.52%
- Jane Austen: 96.10%
- Lewis Carroll: 93.94%
- Mark Twain: 76.62%
- Mary Shelley: 88.57%
- Nathaniel Hawthorne: 82.72%
- Oscar Wilde: 96.05%
- Robert Louis Stevenson: 89.55%
- Rudyard Kipling: 92.42%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 89.73%
- Bram Stoker: 37.80%
- Charles Dickens: 60.88%
- Charlotte Brontë: 67.29%
- H.G. Wells: 30.17%
- H.P. Lovecraft: 58.54%
- Herman Melville: 16.55%
- Jane Austen: 25.91%
- Lewis Carroll: 99.07%
- Mark Twain: 19.34%
- Mary Shelley: 3.87%
- Nathaniel Hawthorne: 52.89%
- Oscar Wilde: 10.94%
- Robert Louis Stevenson: 38.61%
- Rudyard Kipling: 69.95%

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