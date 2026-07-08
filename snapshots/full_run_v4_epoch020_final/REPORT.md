# Training snapshot: full_run_v4_epoch020_final

- Epoch: 20
- Train loss: 0.0180
- Val loss: 0.2077
- Val accuracy: 94.91%
- Held-out dev accuracy: 41.77%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 90.62%
- Bram Stoker: 90.91%
- Charles Dickens: 97.35%
- Charlotte Brontë: 95.92%
- H.G. Wells: 100.00%
- H.P. Lovecraft: 95.45%
- Herman Melville: 97.28%
- Jane Austen: 97.37%
- Lewis Carroll: 100.00%
- Mark Twain: 92.78%
- Mary Shelley: 87.14%
- Nathaniel Hawthorne: 95.12%
- Oscar Wilde: 89.09%
- Robert Louis Stevenson: 93.02%
- Rudyard Kipling: 92.96%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 90.31%
- Bram Stoker: 27.48%
- Charles Dickens: 61.24%
- Charlotte Brontë: 2.82%
- H.G. Wells: 70.93%
- H.P. Lovecraft: 78.05%
- Herman Melville: 27.13%
- Jane Austen: 33.22%
- Lewis Carroll: 96.75%
- Mark Twain: 59.53%
- Mary Shelley: 22.65%
- Nathaniel Hawthorne: 16.40%
- Oscar Wilde: 6.25%
- Robert Louis Stevenson: 78.40%
- Rudyard Kipling: 66.93%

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