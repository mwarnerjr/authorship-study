# Training snapshot: cv_fold2_epoch010_periodic

- Epoch: 10
- Train loss: 0.0535
- Val loss: 0.3958
- Val accuracy: 90.67%
- Held-out dev accuracy: 31.49%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 98.31%
- Bram Stoker: 92.91%
- Charles Dickens: 93.10%
- Charlotte Brontë: 88.00%
- H.G. Wells: 86.11%
- H.P. Lovecraft: 95.45%
- Herman Melville: 83.56%
- Jane Austen: 95.95%
- Lewis Carroll: 100.00%
- Mark Twain: 100.00%
- Mary Shelley: 72.60%
- Nathaniel Hawthorne: 75.41%
- Oscar Wilde: 96.30%
- Robert Louis Stevenson: 78.26%
- Rudyard Kipling: 100.00%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 86.98%
- Bram Stoker: 28.78%
- Charles Dickens: 43.23%
- Charlotte Brontë: 0.11%
- H.G. Wells: 42.86%
- H.P. Lovecraft: 62.09%
- Herman Melville: 0.73%
- Jane Austen: 13.18%
- Lewis Carroll: 95.93%
- Mark Twain: 85.93%
- Mary Shelley: 2.21%
- Nathaniel Hawthorne: 9.93%
- Oscar Wilde: 23.44%
- Robert Louis Stevenson: 44.56%
- Rudyard Kipling: 11.01%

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