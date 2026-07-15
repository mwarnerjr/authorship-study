# Training snapshot: cv_fold0_epoch014_best

- Epoch: 14
- Train loss: 0.0638
- Val loss: 0.2454
- Val accuracy: 93.52%
- Held-out dev accuracy: 48.45%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 93.02%
- Bram Stoker: 88.89%
- Charles Dickens: 94.26%
- Charlotte Brontë: 88.75%
- H.G. Wells: 88.24%
- H.P. Lovecraft: 95.56%
- Herman Melville: 98.63%
- Jane Austen: 98.70%
- Lewis Carroll: 93.94%
- Mark Twain: 93.51%
- Mary Shelley: 94.29%
- Nathaniel Hawthorne: 93.83%
- Oscar Wilde: 89.47%
- Robert Louis Stevenson: 98.51%
- Rudyard Kipling: 93.94%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 88.38%
- Bram Stoker: 19.37%
- Charles Dickens: 63.25%
- Charlotte Brontë: 63.02%
- H.G. Wells: 38.36%
- H.P. Lovecraft: 70.73%
- Herman Melville: 14.71%
- Jane Austen: 63.46%
- Lewis Carroll: 93.52%
- Mark Twain: 14.73%
- Mary Shelley: 22.65%
- Nathaniel Hawthorne: 71.43%
- Oscar Wilde: 7.81%
- Robert Louis Stevenson: 53.47%
- Rudyard Kipling: 77.83%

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