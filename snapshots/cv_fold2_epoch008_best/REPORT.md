# Training snapshot: cv_fold2_epoch008_best

- Epoch: 8
- Train loss: 0.0523
- Val loss: 0.2468
- Val accuracy: 93.46%
- Held-out dev accuracy: 30.79%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 96.61%
- Bram Stoker: 92.91%
- Charles Dickens: 90.52%
- Charlotte Brontë: 89.33%
- H.G. Wells: 86.11%
- H.P. Lovecraft: 97.73%
- Herman Melville: 87.67%
- Jane Austen: 91.89%
- Lewis Carroll: 100.00%
- Mark Twain: 98.61%
- Mary Shelley: 90.41%
- Nathaniel Hawthorne: 98.36%
- Oscar Wilde: 92.59%
- Robert Louis Stevenson: 97.83%
- Rudyard Kipling: 97.56%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 77.51%
- Bram Stoker: 17.03%
- Charles Dickens: 46.78%
- Charlotte Brontë: 0.22%
- H.G. Wells: 50.00%
- H.P. Lovecraft: 72.55%
- Herman Melville: 1.46%
- Jane Austen: 14.20%
- Lewis Carroll: 91.06%
- Mark Twain: 57.79%
- Mary Shelley: 6.63%
- Nathaniel Hawthorne: 17.91%
- Oscar Wilde: 9.38%
- Robert Louis Stevenson: 65.57%
- Rudyard Kipling: 5.62%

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