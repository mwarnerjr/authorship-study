# Training snapshot: cv_fold1_epoch015_periodic

- Epoch: 15
- Train loss: 0.0041
- Val loss: 0.2370
- Val accuracy: 94.24%
- Held-out dev accuracy: 51.49%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 96.51%
- Bram Stoker: 94.62%
- Charles Dickens: 98.44%
- Charlotte Brontë: 87.18%
- H.G. Wells: 87.10%
- H.P. Lovecraft: 100.00%
- Herman Melville: 94.44%
- Jane Austen: 95.83%
- Lewis Carroll: 97.14%
- Mark Twain: 89.87%
- Mary Shelley: 94.52%
- Nathaniel Hawthorne: 98.65%
- Oscar Wilde: 79.55%
- Robert Louis Stevenson: 89.80%
- Rudyard Kipling: 100.00%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 89.93%
- Bram Stoker: 20.27%
- Charles Dickens: 91.58%
- Charlotte Brontë: 29.01%
- H.G. Wells: 55.23%
- H.P. Lovecraft: 91.43%
- Herman Melville: 16.14%
- Jane Austen: 10.68%
- Lewis Carroll: 95.93%
- Mark Twain: 59.53%
- Mary Shelley: 29.83%
- Nathaniel Hawthorne: 10.29%
- Oscar Wilde: 20.89%
- Robert Louis Stevenson: 85.19%
- Rudyard Kipling: 79.77%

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