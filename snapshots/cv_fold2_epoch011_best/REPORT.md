# Training snapshot: cv_fold2_epoch011_best

- Epoch: 11
- Train loss: 0.0517
- Val loss: 0.2302
- Val accuracy: 93.46%
- Held-out dev accuracy: 33.01%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 97.46%
- Bram Stoker: 86.61%
- Charles Dickens: 97.41%
- Charlotte Brontë: 92.00%
- H.G. Wells: 83.33%
- H.P. Lovecraft: 93.18%
- Herman Melville: 90.41%
- Jane Austen: 98.65%
- Lewis Carroll: 100.00%
- Mark Twain: 98.61%
- Mary Shelley: 87.67%
- Nathaniel Hawthorne: 93.44%
- Oscar Wilde: 94.44%
- Robert Louis Stevenson: 89.13%
- Rudyard Kipling: 100.00%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 82.25%
- Bram Stoker: 20.14%
- Charles Dickens: 55.42%
- Charlotte Brontë: 2.06%
- H.G. Wells: 27.04%
- H.P. Lovecraft: 67.97%
- Herman Melville: 2.68%
- Jane Austen: 23.12%
- Lewis Carroll: 95.12%
- Mark Twain: 72.53%
- Mary Shelley: 3.87%
- Nathaniel Hawthorne: 11.70%
- Oscar Wilde: 10.94%
- Robert Louis Stevenson: 47.09%
- Rudyard Kipling: 7.26%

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