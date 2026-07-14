# Training snapshot: full_run_v5_capped_epoch017_best

- Epoch: 17
- Train loss: 0.0354
- Val loss: 0.2409
- Val accuracy: 94.29%
- Held-out dev accuracy: 38.94%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 90.48%
- Bram Stoker: 90.29%
- Charles Dickens: 99.14%
- Charlotte Brontë: 96.15%
- H.G. Wells: 97.78%
- H.P. Lovecraft: 97.56%
- Herman Melville: 93.83%
- Jane Austen: 98.70%
- Lewis Carroll: 95.74%
- Mark Twain: 96.25%
- Mary Shelley: 94.44%
- Nathaniel Hawthorne: 79.17%
- Oscar Wilde: 98.21%
- Robert Louis Stevenson: 97.62%
- Rudyard Kipling: 94.34%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 77.09%
- Bram Stoker: 11.71%
- Charles Dickens: 61.79%
- Charlotte Brontë: 1.08%
- H.G. Wells: 66.28%
- H.P. Lovecraft: 75.61%
- Herman Melville: 8.97%
- Jane Austen: 23.92%
- Lewis Carroll: 97.56%
- Mark Twain: 72.03%
- Mary Shelley: 14.36%
- Nathaniel Hawthorne: 3.22%
- Oscar Wilde: 28.12%
- Robert Louis Stevenson: 88.58%
- Rudyard Kipling: 71.98%

## Hyperparameters
```json
{
  "data": {
    "authors_config": "configs/authors.yaml",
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