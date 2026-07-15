# Training snapshot: cv_fold0_epoch001_best

- Epoch: 1
- Train loss: 1.6906
- Val loss: 1.3166
- Val accuracy: 55.16%
- Held-out dev accuracy: 27.74%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 61.63%
- Bram Stoker: 50.93%
- Charles Dickens: 36.07%
- Charlotte Brontë: 57.50%
- H.G. Wells: 50.00%
- H.P. Lovecraft: 60.00%
- Herman Melville: 68.49%
- Jane Austen: 23.38%
- Lewis Carroll: 57.58%
- Mark Twain: 83.12%
- Mary Shelley: 98.57%
- Nathaniel Hawthorne: 18.52%
- Oscar Wilde: 19.74%
- Robert Louis Stevenson: 85.07%
- Rudyard Kipling: 83.33%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 61.89%
- Bram Stoker: 1.26%
- Charles Dickens: 17.92%
- Charlotte Brontë: 62.08%
- H.G. Wells: 28.02%
- H.P. Lovecraft: 26.83%
- Herman Melville: 17.01%
- Jane Austen: 1.00%
- Lewis Carroll: 23.15%
- Mark Twain: 6.81%
- Mary Shelley: 13.26%
- Nathaniel Hawthorne: 14.59%
- Oscar Wilde: 1.56%
- Robert Louis Stevenson: 64.36%
- Rudyard Kipling: 84.24%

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