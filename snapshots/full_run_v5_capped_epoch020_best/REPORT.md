# Training snapshot: full_run_v5_capped_epoch020_best

- Epoch: 20
- Train loss: 0.0149
- Val loss: 0.2256
- Val accuracy: 94.66%
- Held-out dev accuracy: 42.99%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 94.29%
- Bram Stoker: 91.26%
- Charles Dickens: 98.28%
- Charlotte Brontë: 96.15%
- H.G. Wells: 91.11%
- H.P. Lovecraft: 95.12%
- Herman Melville: 93.83%
- Jane Austen: 100.00%
- Lewis Carroll: 93.62%
- Mark Twain: 93.75%
- Mary Shelley: 100.00%
- Nathaniel Hawthorne: 86.11%
- Oscar Wilde: 91.07%
- Robert Louis Stevenson: 95.24%
- Rudyard Kipling: 98.11%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 90.75%
- Bram Stoker: 14.41%
- Charles Dickens: 65.27%
- Charlotte Brontë: 1.19%
- H.G. Wells: 41.28%
- H.P. Lovecraft: 63.41%
- Herman Melville: 11.95%
- Jane Austen: 71.10%
- Lewis Carroll: 95.93%
- Mark Twain: 69.70%
- Mary Shelley: 27.07%
- Nathaniel Hawthorne: 6.75%
- Oscar Wilde: 23.44%
- Robert Louis Stevenson: 86.42%
- Rudyard Kipling: 76.26%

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