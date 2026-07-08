# Training snapshot: full_run_v4_epoch009_best

- Epoch: 9
- Train loss: 0.0367
- Val loss: 0.2394
- Val accuracy: 94.06%
- Held-out dev accuracy: 41.01%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 86.46%
- Bram Stoker: 86.36%
- Charles Dickens: 96.29%
- Charlotte Brontë: 94.56%
- H.G. Wells: 100.00%
- H.P. Lovecraft: 97.73%
- Herman Melville: 98.64%
- Jane Austen: 98.25%
- Lewis Carroll: 92.31%
- Mark Twain: 96.91%
- Mary Shelley: 87.14%
- Nathaniel Hawthorne: 90.24%
- Oscar Wilde: 94.55%
- Robert Louis Stevenson: 88.37%
- Rudyard Kipling: 92.96%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 85.90%
- Bram Stoker: 13.96%
- Charles Dickens: 57.40%
- Charlotte Brontë: 2.39%
- H.G. Wells: 55.81%
- H.P. Lovecraft: 90.24%
- Herman Melville: 32.87%
- Jane Austen: 50.83%
- Lewis Carroll: 91.87%
- Mark Twain: 73.52%
- Mary Shelley: 11.60%
- Nathaniel Hawthorne: 1.61%
- Oscar Wilde: 12.50%
- Robert Louis Stevenson: 59.88%
- Rudyard Kipling: 80.54%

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