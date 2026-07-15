# Training snapshot: cv_fold2_epoch005_periodic

- Epoch: 5
- Train loss: 0.1677
- Val loss: 0.2923
- Val accuracy: 90.77%
- Held-out dev accuracy: 24.76%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 96.61%
- Bram Stoker: 85.04%
- Charles Dickens: 87.93%
- Charlotte Brontë: 97.33%
- H.G. Wells: 86.11%
- H.P. Lovecraft: 97.73%
- Herman Melville: 93.15%
- Jane Austen: 100.00%
- Lewis Carroll: 90.00%
- Mark Twain: 84.72%
- Mary Shelley: 80.82%
- Nathaniel Hawthorne: 90.16%
- Oscar Wilde: 96.30%
- Robert Louis Stevenson: 89.13%
- Rudyard Kipling: 87.80%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 86.39%
- Bram Stoker: 18.71%
- Charles Dickens: 31.11%
- Charlotte Brontë: 0.98%
- H.G. Wells: 41.33%
- H.P. Lovecraft: 86.27%
- Herman Melville: 2.68%
- Jane Austen: 21.30%
- Lewis Carroll: 87.80%
- Mark Twain: 28.81%
- Mary Shelley: 1.10%
- Nathaniel Hawthorne: 13.48%
- Oscar Wilde: 12.50%
- Robert Louis Stevenson: 60.76%
- Rudyard Kipling: 1.87%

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