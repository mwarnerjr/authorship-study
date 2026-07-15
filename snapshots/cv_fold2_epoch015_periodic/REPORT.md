# Training snapshot: cv_fold2_epoch015_periodic

- Epoch: 15
- Train loss: 0.0531
- Val loss: 0.3006
- Val accuracy: 92.60%
- Held-out dev accuracy: 30.85%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 98.31%
- Bram Stoker: 85.83%
- Charles Dickens: 97.41%
- Charlotte Brontë: 90.67%
- H.G. Wells: 91.67%
- H.P. Lovecraft: 93.18%
- Herman Melville: 76.71%
- Jane Austen: 98.65%
- Lewis Carroll: 100.00%
- Mark Twain: 94.44%
- Mary Shelley: 93.15%
- Nathaniel Hawthorne: 96.72%
- Oscar Wilde: 92.59%
- Robert Louis Stevenson: 82.61%
- Rudyard Kipling: 100.00%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 88.17%
- Bram Stoker: 12.71%
- Charles Dickens: 50.82%
- Charlotte Brontë: 2.17%
- H.G. Wells: 37.76%
- H.P. Lovecraft: 79.08%
- Herman Melville: 0.73%
- Jane Austen: 26.17%
- Lewis Carroll: 96.75%
- Mark Twain: 38.53%
- Mary Shelley: 9.39%
- Nathaniel Hawthorne: 24.65%
- Oscar Wilde: 12.50%
- Robert Louis Stevenson: 47.34%
- Rudyard Kipling: 10.77%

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