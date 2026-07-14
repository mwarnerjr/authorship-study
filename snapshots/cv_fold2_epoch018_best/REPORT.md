# Training snapshot: cv_fold2_epoch018_best

- Epoch: 18
- Train loss: 0.0140
- Val loss: 0.2703
- Val accuracy: 93.81%
- Held-out dev accuracy: 31.68%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 94.39%
- Bram Stoker: 84.52%
- Charles Dickens: 97.60%
- Charlotte Brontë: 96.05%
- H.G. Wells: 94.44%
- H.P. Lovecraft: 100.00%
- Herman Melville: 89.66%
- Jane Austen: 98.57%
- Lewis Carroll: 100.00%
- Mark Twain: 88.00%
- Mary Shelley: 95.38%
- Nathaniel Hawthorne: 92.06%
- Oscar Wilde: 96.08%
- Robert Louis Stevenson: 85.37%
- Rudyard Kipling: 100.00%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 78.70%
- Bram Stoker: 23.50%
- Charles Dickens: 59.39%
- Charlotte Brontë: 1.08%
- H.G. Wells: 35.20%
- H.P. Lovecraft: 77.12%
- Herman Melville: 1.71%
- Jane Austen: 14.60%
- Lewis Carroll: 95.12%
- Mark Twain: 37.35%
- Mary Shelley: 24.31%
- Nathaniel Hawthorne: 10.28%
- Oscar Wilde: 39.06%
- Robert Louis Stevenson: 55.95%
- Rudyard Kipling: 7.73%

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