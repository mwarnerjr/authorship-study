# Training snapshot: cv_fold2_epoch020_final

- Epoch: 20
- Train loss: 0.0184
- Val loss: 0.4738
- Val accuracy: 89.62%
- Held-out dev accuracy: 32.78%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 96.26%
- Bram Stoker: 72.62%
- Charles Dickens: 88.00%
- Charlotte Brontë: 92.11%
- H.G. Wells: 97.22%
- H.P. Lovecraft: 92.86%
- Herman Melville: 89.66%
- Jane Austen: 88.57%
- Lewis Carroll: 100.00%
- Mark Twain: 85.33%
- Mary Shelley: 93.85%
- Nathaniel Hawthorne: 93.65%
- Oscar Wilde: 82.35%
- Robert Louis Stevenson: 87.80%
- Rudyard Kipling: 95.00%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 90.53%
- Bram Stoker: 16.79%
- Charles Dickens: 69.24%
- Charlotte Brontë: 0.43%
- H.G. Wells: 39.80%
- H.P. Lovecraft: 66.67%
- Herman Melville: 0.73%
- Jane Austen: 1.22%
- Lewis Carroll: 97.56%
- Mark Twain: 27.81%
- Mary Shelley: 14.92%
- Nathaniel Hawthorne: 25.35%
- Oscar Wilde: 17.19%
- Robert Louis Stevenson: 54.94%
- Rudyard Kipling: 14.29%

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