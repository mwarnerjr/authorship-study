# Training snapshot: cv_fold0_epoch002_best

- Epoch: 2
- Train loss: 0.9072
- Val loss: 0.7328
- Val accuracy: 76.92%
- Held-out dev accuracy: 38.46%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 75.82%
- Bram Stoker: 52.05%
- Charles Dickens: 69.60%
- Charlotte Brontë: 72.60%
- H.G. Wells: 80.56%
- H.P. Lovecraft: 88.89%
- Herman Melville: 77.33%
- Jane Austen: 81.01%
- Lewis Carroll: 80.39%
- Mark Twain: 83.82%
- Mary Shelley: 94.74%
- Nathaniel Hawthorne: 65.75%
- Oscar Wilde: 88.33%
- Robert Louis Stevenson: 79.49%
- Rudyard Kipling: 81.25%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 72.70%
- Bram Stoker: 1.73%
- Charles Dickens: 34.55%
- Charlotte Brontë: 73.56%
- H.G. Wells: 57.76%
- H.P. Lovecraft: 90.24%
- Herman Melville: 9.43%
- Jane Austen: 36.21%
- Lewis Carroll: 31.48%
- Mark Twain: 27.25%
- Mary Shelley: 24.31%
- Nathaniel Hawthorne: 42.55%
- Oscar Wilde: 20.31%
- Robert Louis Stevenson: 31.68%
- Rudyard Kipling: 48.77%

## Hyperparameters
```json
{
  "data": {
    "authors_config": "cv_runs/fold0/authors.yaml",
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