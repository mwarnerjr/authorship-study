# Training snapshot: cv_fold0_epoch007_best

- Epoch: 7
- Train loss: 0.0891
- Val loss: 0.3782
- Val accuracy: 88.86%
- Held-out dev accuracy: 49.06%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 90.70%
- Bram Stoker: 94.44%
- Charles Dickens: 80.33%
- Charlotte Brontë: 87.50%
- H.G. Wells: 88.24%
- H.P. Lovecraft: 95.56%
- Herman Melville: 95.89%
- Jane Austen: 76.62%
- Lewis Carroll: 87.88%
- Mark Twain: 89.61%
- Mary Shelley: 94.29%
- Nathaniel Hawthorne: 97.53%
- Oscar Wilde: 77.63%
- Robert Louis Stevenson: 88.06%
- Rudyard Kipling: 93.94%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 84.59%
- Bram Stoker: 46.30%
- Charles Dickens: 36.75%
- Charlotte Brontë: 80.77%
- H.G. Wells: 56.03%
- H.P. Lovecraft: 90.24%
- Herman Melville: 7.82%
- Jane Austen: 15.61%
- Lewis Carroll: 95.37%
- Mark Twain: 9.01%
- Mary Shelley: 16.02%
- Nathaniel Hawthorne: 94.83%
- Oscar Wilde: 1.56%
- Robert Louis Stevenson: 29.70%
- Rudyard Kipling: 75.86%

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