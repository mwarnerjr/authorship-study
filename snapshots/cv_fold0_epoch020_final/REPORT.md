# Training snapshot: cv_fold0_epoch020_final

- Epoch: 20
- Train loss: 0.0002
- Val loss: 0.1949
- Val accuracy: 94.99%
- Held-out dev accuracy: 50.71%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 91.21%
- Bram Stoker: 91.78%
- Charles Dickens: 94.40%
- Charlotte Brontë: 95.89%
- H.G. Wells: 94.44%
- H.P. Lovecraft: 98.15%
- Herman Melville: 97.33%
- Jane Austen: 100.00%
- Lewis Carroll: 94.12%
- Mark Twain: 92.65%
- Mary Shelley: 96.49%
- Nathaniel Hawthorne: 93.15%
- Oscar Wilde: 91.67%
- Robert Louis Stevenson: 96.15%
- Rudyard Kipling: 98.44%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 87.30%
- Bram Stoker: 23.62%
- Charles Dickens: 53.75%
- Charlotte Brontë: 73.43%
- H.G. Wells: 56.03%
- H.P. Lovecraft: 90.24%
- Herman Melville: 11.72%
- Jane Austen: 37.21%
- Lewis Carroll: 95.37%
- Mark Twain: 34.95%
- Mary Shelley: 26.52%
- Nathaniel Hawthorne: 74.16%
- Oscar Wilde: 23.44%
- Robert Louis Stevenson: 38.61%
- Rudyard Kipling: 75.86%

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