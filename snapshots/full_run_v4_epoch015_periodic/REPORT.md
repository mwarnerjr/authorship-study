# Training snapshot: full_run_v4_epoch015_periodic

- Epoch: 15
- Train loss: 0.0271
- Val loss: 0.2698
- Val accuracy: 93.02%
- Held-out dev accuracy: 36.31%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 81.25%
- Bram Stoker: 95.45%
- Charles Dickens: 90.19%
- Charlotte Brontë: 98.64%
- H.G. Wells: 92.50%
- H.P. Lovecraft: 95.45%
- Herman Melville: 93.88%
- Jane Austen: 100.00%
- Lewis Carroll: 97.44%
- Mark Twain: 90.72%
- Mary Shelley: 94.29%
- Nathaniel Hawthorne: 95.12%
- Oscar Wilde: 94.55%
- Robert Louis Stevenson: 88.37%
- Rudyard Kipling: 92.96%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 81.06%
- Bram Stoker: 32.88%
- Charles Dickens: 36.38%
- Charlotte Brontë: 3.36%
- H.G. Wells: 41.28%
- H.P. Lovecraft: 95.12%
- Herman Melville: 8.97%
- Jane Austen: 39.53%
- Lewis Carroll: 96.75%
- Mark Twain: 56.99%
- Mary Shelley: 19.89%
- Nathaniel Hawthorne: 13.83%
- Oscar Wilde: 23.44%
- Robert Louis Stevenson: 78.70%
- Rudyard Kipling: 69.26%

## Hyperparameters
```json
{
  "data": {
    "authors_config": "configs/authors.yaml",
    "chunk_size_tokens": 300,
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
  "git_commit": "406ac926659d0fc9264c28ff9b654e00b5a64b0e",
  "platform": "Linux-5.15.0-185-generic-x86_64-with-glibc2.35",
  "python_version": "3.10.12",
  "torch_version": "2.3.1+rocm5.7"
}
```