# Training snapshot: cv_fold1_epoch001_best

- Epoch: 1
- Train loss: 1.7423
- Val loss: 1.5169
- Val accuracy: 47.97%
- Held-out dev accuracy: 23.64%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 93.02%
- Bram Stoker: 62.31%
- Charles Dickens: 27.34%
- Charlotte Brontë: 24.36%
- H.G. Wells: 22.58%
- H.P. Lovecraft: 93.02%
- Herman Melville: 22.22%
- Jane Austen: 58.33%
- Lewis Carroll: 45.71%
- Mark Twain: 94.94%
- Mary Shelley: 36.99%
- Nathaniel Hawthorne: 21.62%
- Oscar Wilde: 0.00%
- Robert Louis Stevenson: 75.51%
- Rudyard Kipling: 26.15%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 82.31%
- Bram Stoker: 14.41%
- Charles Dickens: 18.50%
- Charlotte Brontë: 12.34%
- H.G. Wells: 18.02%
- H.P. Lovecraft: 92.86%
- Herman Melville: 1.05%
- Jane Austen: 1.73%
- Lewis Carroll: 29.27%
- Mark Twain: 86.44%
- Mary Shelley: 0.00%
- Nathaniel Hawthorne: 0.96%
- Oscar Wilde: 0.00%
- Robert Louis Stevenson: 55.56%
- Rudyard Kipling: 23.74%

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