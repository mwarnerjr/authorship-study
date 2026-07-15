# Training snapshot: cv_fold2_epoch020_best

- Epoch: 20
- Train loss: 0.0002
- Val loss: 0.1923
- Val accuracy: 95.38%
- Held-out dev accuracy: 36.51%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 97.46%
- Bram Stoker: 92.91%
- Charles Dickens: 98.28%
- Charlotte Brontë: 94.67%
- H.G. Wells: 86.11%
- H.P. Lovecraft: 97.73%
- Herman Melville: 86.30%
- Jane Austen: 98.65%
- Lewis Carroll: 100.00%
- Mark Twain: 97.22%
- Mary Shelley: 94.52%
- Nathaniel Hawthorne: 98.36%
- Oscar Wilde: 100.00%
- Robert Louis Stevenson: 86.96%
- Rudyard Kipling: 100.00%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 82.25%
- Bram Stoker: 24.46%
- Charles Dickens: 56.77%
- Charlotte Brontë: 4.77%
- H.G. Wells: 33.16%
- H.P. Lovecraft: 83.01%
- Herman Melville: 1.71%
- Jane Austen: 33.67%
- Lewis Carroll: 96.75%
- Mark Twain: 64.99%
- Mary Shelley: 13.81%
- Nathaniel Hawthorne: 23.76%
- Oscar Wilde: 25.00%
- Robert Louis Stevenson: 52.91%
- Rudyard Kipling: 9.13%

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