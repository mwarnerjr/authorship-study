# Training snapshot: cv_fold0_epoch001_best

- Epoch: 1
- Train loss: 1.6638
- Val loss: 1.0919
- Val accuracy: 63.77%
- Held-out dev accuracy: 30.81%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 58.24%
- Bram Stoker: 41.10%
- Charles Dickens: 82.40%
- Charlotte Brontë: 69.86%
- H.G. Wells: 36.11%
- H.P. Lovecraft: 59.26%
- Herman Melville: 77.33%
- Jane Austen: 88.61%
- Lewis Carroll: 58.82%
- Mark Twain: 76.47%
- Mary Shelley: 80.70%
- Nathaniel Hawthorne: 31.51%
- Oscar Wilde: 51.67%
- Robert Louis Stevenson: 46.15%
- Rudyard Kipling: 71.88%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 53.78%
- Bram Stoker: 1.26%
- Charles Dickens: 48.99%
- Charlotte Brontë: 73.43%
- H.G. Wells: 29.31%
- H.P. Lovecraft: 48.78%
- Herman Melville: 10.57%
- Jane Austen: 25.25%
- Lewis Carroll: 18.52%
- Mark Twain: 7.47%
- Mary Shelley: 2.76%
- Nathaniel Hawthorne: 13.98%
- Oscar Wilde: 4.69%
- Robert Louis Stevenson: 32.67%
- Rudyard Kipling: 43.35%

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