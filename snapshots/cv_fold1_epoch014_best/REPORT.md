# Training snapshot: cv_fold1_epoch014_best

- Epoch: 14
- Train loss: 0.0317
- Val loss: 0.1955
- Val accuracy: 94.71%
- Held-out dev accuracy: 56.35%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 98.84%
- Bram Stoker: 93.85%
- Charles Dickens: 94.53%
- Charlotte Brontë: 94.87%
- H.G. Wells: 80.65%
- H.P. Lovecraft: 100.00%
- Herman Melville: 98.61%
- Jane Austen: 94.44%
- Lewis Carroll: 97.14%
- Mark Twain: 97.47%
- Mary Shelley: 86.30%
- Nathaniel Hawthorne: 94.59%
- Oscar Wilde: 88.64%
- Robert Louis Stevenson: 93.88%
- Rudyard Kipling: 100.00%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 91.40%
- Bram Stoker: 24.32%
- Charles Dickens: 80.54%
- Charlotte Brontë: 59.92%
- H.G. Wells: 34.30%
- H.P. Lovecraft: 87.14%
- Herman Melville: 26.36%
- Jane Austen: 35.79%
- Lewis Carroll: 95.93%
- Mark Twain: 67.37%
- Mary Shelley: 17.68%
- Nathaniel Hawthorne: 3.54%
- Oscar Wilde: 25.78%
- Robert Louis Stevenson: 87.35%
- Rudyard Kipling: 78.60%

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