# Training snapshot: cv_fold1_epoch010_best

- Epoch: 10
- Train loss: 0.0255
- Val loss: 0.2869
- Val accuracy: 92.63%
- Held-out dev accuracy: 53.13%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 100.00%
- Bram Stoker: 94.62%
- Charles Dickens: 94.53%
- Charlotte Brontë: 88.46%
- H.G. Wells: 77.42%
- H.P. Lovecraft: 97.67%
- Herman Melville: 97.22%
- Jane Austen: 93.06%
- Lewis Carroll: 97.14%
- Mark Twain: 96.20%
- Mary Shelley: 94.52%
- Nathaniel Hawthorne: 82.43%
- Oscar Wilde: 77.27%
- Robert Louis Stevenson: 85.71%
- Rudyard Kipling: 96.92%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 93.86%
- Bram Stoker: 42.79%
- Charles Dickens: 88.61%
- Charlotte Brontë: 38.68%
- H.G. Wells: 41.86%
- H.P. Lovecraft: 87.14%
- Herman Melville: 19.40%
- Jane Austen: 16.48%
- Lewis Carroll: 95.93%
- Mark Twain: 72.46%
- Mary Shelley: 27.07%
- Nathaniel Hawthorne: 1.61%
- Oscar Wilde: 11.11%
- Robert Louis Stevenson: 81.17%
- Rudyard Kipling: 70.04%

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