# Training snapshot: full_run_v5_capped_epoch001_best

- Epoch: 1
- Train loss: 1.6544
- Val loss: 1.0470
- Val accuracy: 64.70%
- Held-out dev accuracy: 25.27%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 53.33%
- Bram Stoker: 55.34%
- Charles Dickens: 74.14%
- Charlotte Brontë: 78.21%
- H.G. Wells: 11.11%
- H.P. Lovecraft: 60.98%
- Herman Melville: 88.89%
- Jane Austen: 96.10%
- Lewis Carroll: 85.11%
- Mark Twain: 58.75%
- Mary Shelley: 81.94%
- Nathaniel Hawthorne: 56.94%
- Oscar Wilde: 41.07%
- Robert Louis Stevenson: 45.24%
- Rudyard Kipling: 49.06%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 65.64%
- Bram Stoker: 8.11%
- Charles Dickens: 38.03%
- Charlotte Brontë: 0.22%
- H.G. Wells: 11.05%
- H.P. Lovecraft: 41.46%
- Herman Melville: 17.24%
- Jane Austen: 26.25%
- Lewis Carroll: 95.12%
- Mark Twain: 43.86%
- Mary Shelley: 11.60%
- Nathaniel Hawthorne: 1.93%
- Oscar Wilde: 7.81%
- Robert Louis Stevenson: 52.78%
- Rudyard Kipling: 26.46%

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