# Training snapshot: cv_fold0_epoch020_final

- Epoch: 20
- Train loss: 0.0552
- Val loss: 0.3132
- Val accuracy: 91.87%
- Held-out dev accuracy: 43.25%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 90.70%
- Bram Stoker: 93.52%
- Charles Dickens: 82.79%
- Charlotte Brontë: 90.00%
- H.G. Wells: 94.12%
- H.P. Lovecraft: 97.78%
- Herman Melville: 100.00%
- Jane Austen: 100.00%
- Lewis Carroll: 81.82%
- Mark Twain: 92.21%
- Mary Shelley: 95.71%
- Nathaniel Hawthorne: 80.25%
- Oscar Wilde: 93.42%
- Robert Louis Stevenson: 97.01%
- Rudyard Kipling: 93.94%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 85.68%
- Bram Stoker: 13.39%
- Charles Dickens: 32.91%
- Charlotte Brontë: 51.80%
- H.G. Wells: 53.45%
- H.P. Lovecraft: 78.05%
- Herman Melville: 23.22%
- Jane Austen: 70.43%
- Lewis Carroll: 90.74%
- Mark Twain: 21.76%
- Mary Shelley: 18.23%
- Nathaniel Hawthorne: 55.02%
- Oscar Wilde: 35.94%
- Robert Louis Stevenson: 51.49%
- Rudyard Kipling: 64.04%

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