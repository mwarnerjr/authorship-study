# Training snapshot: cv_fold1_epoch001_best

- Epoch: 1
- Train loss: 1.8173
- Val loss: 1.1504
- Val accuracy: 63.50%
- Held-out dev accuracy: 46.33%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 81.82%
- Bram Stoker: 60.55%
- Charles Dickens: 73.04%
- Charlotte Brontë: 46.25%
- H.G. Wells: 55.32%
- H.P. Lovecraft: 84.44%
- Herman Melville: 81.54%
- Jane Austen: 75.00%
- Lewis Carroll: 67.65%
- Mark Twain: 78.95%
- Mary Shelley: 61.64%
- Nathaniel Hawthorne: 34.25%
- Oscar Wilde: 31.25%
- Robert Louis Stevenson: 65.22%
- Rudyard Kipling: 43.24%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 70.76%
- Bram Stoker: 13.96%
- Charles Dickens: 75.43%
- Charlotte Brontë: 41.98%
- H.G. Wells: 31.40%
- H.P. Lovecraft: 97.14%
- Herman Melville: 23.93%
- Jane Austen: 47.10%
- Lewis Carroll: 21.95%
- Mark Twain: 62.29%
- Mary Shelley: 1.10%
- Nathaniel Hawthorne: 0.32%
- Oscar Wilde: 1.33%
- Robert Louis Stevenson: 54.32%
- Rudyard Kipling: 53.31%

## Hyperparameters
```json
{
  "data": {
    "authors_config": "cv_runs/fold1/authors.yaml",
    "chunk_size_tokens": 300,
    "max_excerpts_per_work": 400,
    "max_vocab_size": 20000,
    "processed_dir": "data/processed",
    "val_fraction": 0.1
  },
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
  "git_commit": "75678d932bfa9f7ac79481dbe516b50b7491779a",
  "platform": "Linux-5.15.0-185-generic-x86_64-with-glibc2.35",
  "python_version": "3.10.12",
  "torch_version": "2.3.1+rocm5.7"
}
```