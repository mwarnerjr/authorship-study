# Training snapshot: cv_fold1_epoch011_best

- Epoch: 11
- Train loss: 0.0539
- Val loss: 0.2552
- Val accuracy: 93.74%
- Held-out dev accuracy: 56.13%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 94.81%
- Bram Stoker: 93.58%
- Charles Dickens: 95.65%
- Charlotte Brontë: 90.00%
- H.G. Wells: 82.98%
- H.P. Lovecraft: 84.44%
- Herman Melville: 95.38%
- Jane Austen: 96.05%
- Lewis Carroll: 94.12%
- Mark Twain: 93.42%
- Mary Shelley: 94.52%
- Nathaniel Hawthorne: 94.52%
- Oscar Wilde: 100.00%
- Robert Louis Stevenson: 91.30%
- Rudyard Kipling: 100.00%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 91.40%
- Bram Stoker: 14.41%
- Charles Dickens: 93.31%
- Charlotte Brontë: 64.89%
- H.G. Wells: 33.72%
- H.P. Lovecraft: 65.71%
- Herman Melville: 16.72%
- Jane Austen: 22.61%
- Lewis Carroll: 95.93%
- Mark Twain: 63.14%
- Mary Shelley: 5.52%
- Nathaniel Hawthorne: 5.79%
- Oscar Wilde: 42.22%
- Robert Louis Stevenson: 79.94%
- Rudyard Kipling: 74.32%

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