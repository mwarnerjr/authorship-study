# Training snapshot: cv_fold0_epoch010_best

- Epoch: 10
- Train loss: 0.0397
- Val loss: 0.2703
- Val accuracy: 92.81%
- Held-out dev accuracy: 46.31%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 82.42%
- Bram Stoker: 82.19%
- Charles Dickens: 96.80%
- Charlotte Brontë: 89.04%
- H.G. Wells: 91.67%
- H.P. Lovecraft: 87.04%
- Herman Melville: 96.00%
- Jane Austen: 100.00%
- Lewis Carroll: 90.20%
- Mark Twain: 97.06%
- Mary Shelley: 94.74%
- Nathaniel Hawthorne: 98.63%
- Oscar Wilde: 91.67%
- Robert Louis Stevenson: 97.44%
- Rudyard Kipling: 93.75%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 79.46%
- Bram Stoker: 6.61%
- Charles Dickens: 67.28%
- Charlotte Brontë: 67.96%
- H.G. Wells: 59.48%
- H.P. Lovecraft: 70.73%
- Herman Melville: 9.66%
- Jane Austen: 24.25%
- Lewis Carroll: 87.04%
- Mark Twain: 29.23%
- Mary Shelley: 18.23%
- Nathaniel Hawthorne: 80.85%
- Oscar Wilde: 4.69%
- Robert Louis Stevenson: 39.60%
- Rudyard Kipling: 67.00%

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