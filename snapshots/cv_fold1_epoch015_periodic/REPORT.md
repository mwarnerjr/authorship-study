# Training snapshot: cv_fold1_epoch015_periodic

- Epoch: 15
- Train loss: 0.0337
- Val loss: 0.3835
- Val accuracy: 90.70%
- Held-out dev accuracy: 48.85%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 90.91%
- Bram Stoker: 95.41%
- Charles Dickens: 86.09%
- Charlotte Brontë: 82.50%
- H.G. Wells: 95.74%
- H.P. Lovecraft: 97.78%
- Herman Melville: 95.38%
- Jane Austen: 92.11%
- Lewis Carroll: 97.06%
- Mark Twain: 68.42%
- Mary Shelley: 93.15%
- Nathaniel Hawthorne: 94.52%
- Oscar Wilde: 78.12%
- Robert Louis Stevenson: 100.00%
- Rudyard Kipling: 100.00%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 88.70%
- Bram Stoker: 36.04%
- Charles Dickens: 63.22%
- Charlotte Brontë: 53.56%
- H.G. Wells: 51.74%
- H.P. Lovecraft: 98.57%
- Herman Melville: 12.08%
- Jane Austen: 41.29%
- Lewis Carroll: 95.12%
- Mark Twain: 43.01%
- Mary Shelley: 18.78%
- Nathaniel Hawthorne: 6.75%
- Oscar Wilde: 8.00%
- Robert Louis Stevenson: 89.20%
- Rudyard Kipling: 73.54%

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