# Training snapshot: cv_fold1_epoch004_best

- Epoch: 4
- Train loss: 0.2905
- Val loss: 0.3426
- Val accuracy: 89.63%
- Held-out dev accuracy: 52.10%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 97.40%
- Bram Stoker: 91.74%
- Charles Dickens: 91.30%
- Charlotte Brontë: 72.50%
- H.G. Wells: 89.36%
- H.P. Lovecraft: 91.11%
- Herman Melville: 92.31%
- Jane Austen: 86.84%
- Lewis Carroll: 88.24%
- Mark Twain: 84.21%
- Mary Shelley: 86.30%
- Nathaniel Hawthorne: 89.04%
- Oscar Wilde: 93.75%
- Robert Louis Stevenson: 95.65%
- Rudyard Kipling: 98.65%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 96.07%
- Bram Stoker: 12.61%
- Charles Dickens: 82.47%
- Charlotte Brontë: 41.60%
- H.G. Wells: 48.84%
- H.P. Lovecraft: 94.29%
- Herman Melville: 25.78%
- Jane Austen: 14.91%
- Lewis Carroll: 95.12%
- Mark Twain: 59.75%
- Mary Shelley: 2.76%
- Nathaniel Hawthorne: 2.57%
- Oscar Wilde: 38.67%
- Robert Louis Stevenson: 80.25%
- Rudyard Kipling: 84.82%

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