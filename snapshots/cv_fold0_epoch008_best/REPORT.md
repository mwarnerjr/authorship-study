# Training snapshot: cv_fold0_epoch008_best

- Epoch: 8
- Train loss: 0.0867
- Val loss: 0.3475
- Val accuracy: 90.32%
- Held-out dev accuracy: 51.17%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 87.21%
- Bram Stoker: 96.30%
- Charles Dickens: 87.70%
- Charlotte Brontë: 92.50%
- H.G. Wells: 82.35%
- H.P. Lovecraft: 97.78%
- Herman Melville: 97.26%
- Jane Austen: 100.00%
- Lewis Carroll: 93.94%
- Mark Twain: 68.83%
- Mary Shelley: 85.71%
- Nathaniel Hawthorne: 85.19%
- Oscar Wilde: 92.11%
- Robert Louis Stevenson: 92.54%
- Rudyard Kipling: 96.97%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 84.59%
- Bram Stoker: 33.54%
- Charles Dickens: 58.50%
- Charlotte Brontë: 90.92%
- H.G. Wells: 42.67%
- H.P. Lovecraft: 78.05%
- Herman Melville: 11.72%
- Jane Austen: 74.09%
- Lewis Carroll: 95.37%
- Mark Twain: 3.96%
- Mary Shelley: 6.63%
- Nathaniel Hawthorne: 51.37%
- Oscar Wilde: 23.44%
- Robert Louis Stevenson: 29.70%
- Rudyard Kipling: 74.88%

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