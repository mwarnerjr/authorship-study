# Training snapshot: cv_fold2_epoch001_best

- Epoch: 1
- Train loss: 1.8489
- Val loss: 1.1928
- Val accuracy: 58.88%
- Held-out dev accuracy: 12.48%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 74.77%
- Bram Stoker: 44.05%
- Charles Dickens: 45.60%
- Charlotte Brontë: 78.95%
- H.G. Wells: 50.00%
- H.P. Lovecraft: 40.48%
- Herman Melville: 42.53%
- Jane Austen: 58.57%
- Lewis Carroll: 85.00%
- Mark Twain: 53.33%
- Mary Shelley: 86.15%
- Nathaniel Hawthorne: 49.21%
- Oscar Wilde: 60.78%
- Robert Louis Stevenson: 60.98%
- Rudyard Kipling: 65.00%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 61.54%
- Bram Stoker: 17.03%
- Charles Dickens: 9.28%
- Charlotte Brontë: 0.87%
- H.G. Wells: 26.02%
- H.P. Lovecraft: 41.83%
- Herman Melville: 0.49%
- Jane Austen: 2.23%
- Lewis Carroll: 78.86%
- Mark Twain: 17.76%
- Mary Shelley: 8.29%
- Nathaniel Hawthorne: 7.98%
- Oscar Wilde: 7.81%
- Robert Louis Stevenson: 26.33%
- Rudyard Kipling: 0.00%

## Hyperparameters
```json
{
  "data": {
    "authors_config": "cv_runs/fold2/authors.yaml",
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