# Training snapshot: cv_fold1_epoch003_best

- Epoch: 3
- Train loss: 0.5049
- Val loss: 0.4359
- Val accuracy: 86.50%
- Held-out dev accuracy: 55.83%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 81.82%
- Bram Stoker: 87.16%
- Charles Dickens: 86.96%
- Charlotte Brontë: 83.75%
- H.G. Wells: 78.72%
- H.P. Lovecraft: 88.89%
- Herman Melville: 90.77%
- Jane Austen: 90.79%
- Lewis Carroll: 94.12%
- Mark Twain: 84.21%
- Mary Shelley: 90.41%
- Nathaniel Hawthorne: 93.15%
- Oscar Wilde: 84.38%
- Robert Louis Stevenson: 56.52%
- Rudyard Kipling: 95.95%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 76.41%
- Bram Stoker: 14.41%
- Charles Dickens: 79.92%
- Charlotte Brontë: 74.94%
- H.G. Wells: 64.53%
- H.P. Lovecraft: 91.43%
- Herman Melville: 21.49%
- Jane Austen: 47.25%
- Lewis Carroll: 95.93%
- Mark Twain: 61.65%
- Mary Shelley: 22.65%
- Nathaniel Hawthorne: 2.25%
- Oscar Wilde: 26.22%
- Robert Louis Stevenson: 55.56%
- Rudyard Kipling: 70.04%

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