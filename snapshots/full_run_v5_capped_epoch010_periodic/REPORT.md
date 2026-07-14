# Training snapshot: full_run_v5_capped_epoch010_periodic

- Epoch: 10
- Train loss: 0.0211
- Val loss: 0.2891
- Val accuracy: 92.79%
- Held-out dev accuracy: 36.75%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 89.52%
- Bram Stoker: 90.29%
- Charles Dickens: 90.52%
- Charlotte Brontë: 98.72%
- H.G. Wells: 93.33%
- H.P. Lovecraft: 97.56%
- Herman Melville: 95.06%
- Jane Austen: 96.10%
- Lewis Carroll: 97.87%
- Mark Twain: 90.00%
- Mary Shelley: 81.94%
- Nathaniel Hawthorne: 90.28%
- Oscar Wilde: 94.64%
- Robert Louis Stevenson: 100.00%
- Rudyard Kipling: 98.11%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 77.09%
- Bram Stoker: 17.12%
- Charles Dickens: 42.60%
- Charlotte Brontë: 3.36%
- H.G. Wells: 58.14%
- H.P. Lovecraft: 92.68%
- Herman Melville: 14.02%
- Jane Austen: 42.52%
- Lewis Carroll: 91.06%
- Mark Twain: 47.88%
- Mary Shelley: 3.31%
- Nathaniel Hawthorne: 9.32%
- Oscar Wilde: 20.31%
- Robert Louis Stevenson: 82.72%
- Rudyard Kipling: 90.27%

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