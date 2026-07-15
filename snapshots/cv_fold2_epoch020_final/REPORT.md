# Training snapshot: cv_fold2_epoch020_final

- Epoch: 20
- Train loss: 0.0434
- Val loss: 0.2880
- Val accuracy: 93.08%
- Held-out dev accuracy: 33.62%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 95.76%
- Bram Stoker: 93.70%
- Charles Dickens: 99.14%
- Charlotte Brontë: 92.00%
- H.G. Wells: 80.56%
- H.P. Lovecraft: 97.73%
- Herman Melville: 83.56%
- Jane Austen: 98.65%
- Lewis Carroll: 70.00%
- Mark Twain: 97.22%
- Mary Shelley: 94.52%
- Nathaniel Hawthorne: 93.44%
- Oscar Wilde: 96.30%
- Robert Louis Stevenson: 82.61%
- Rudyard Kipling: 95.12%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 77.51%
- Bram Stoker: 17.27%
- Charles Dickens: 51.88%
- Charlotte Brontë: 2.93%
- H.G. Wells: 35.71%
- H.P. Lovecraft: 80.39%
- Herman Melville: 0.73%
- Jane Austen: 18.26%
- Lewis Carroll: 94.31%
- Mark Twain: 72.86%
- Mary Shelley: 26.52%
- Nathaniel Hawthorne: 22.70%
- Oscar Wilde: 18.75%
- Robert Louis Stevenson: 47.85%
- Rudyard Kipling: 3.98%

## Hyperparameters
```json
{
  "data": {
    "authors_config": "cv_runs_stoker_aug/fold2/authors.yaml",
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