# Training snapshot: cv_fold1_epoch003_best

- Epoch: 3
- Train loss: 0.5274
- Val loss: 0.6083
- Val accuracy: 79.41%
- Held-out dev accuracy: 53.46%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 86.05%
- Bram Stoker: 85.38%
- Charles Dickens: 88.28%
- Charlotte Brontë: 83.33%
- H.G. Wells: 64.52%
- H.P. Lovecraft: 34.88%
- Herman Melville: 81.94%
- Jane Austen: 84.72%
- Lewis Carroll: 97.14%
- Mark Twain: 97.47%
- Mary Shelley: 75.34%
- Nathaniel Hawthorne: 40.54%
- Oscar Wilde: 88.64%
- Robert Louis Stevenson: 73.47%
- Rudyard Kipling: 80.00%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 81.82%
- Bram Stoker: 16.67%
- Charles Dickens: 79.99%
- Charlotte Brontë: 76.97%
- H.G. Wells: 50.58%
- H.P. Lovecraft: 37.14%
- Herman Melville: 11.27%
- Jane Austen: 23.08%
- Lewis Carroll: 94.31%
- Mark Twain: 81.57%
- Mary Shelley: 0.00%
- Nathaniel Hawthorne: 0.00%
- Oscar Wilde: 35.56%
- Robert Louis Stevenson: 67.90%
- Rudyard Kipling: 70.43%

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