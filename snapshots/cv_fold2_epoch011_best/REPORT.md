# Training snapshot: cv_fold2_epoch011_best

- Epoch: 11
- Train loss: 0.0294
- Val loss: 0.3293
- Val accuracy: 92.51%
- Held-out dev accuracy: 35.08%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 88.79%
- Bram Stoker: 89.29%
- Charles Dickens: 95.20%
- Charlotte Brontë: 98.68%
- H.G. Wells: 88.89%
- H.P. Lovecraft: 92.86%
- Herman Melville: 93.10%
- Jane Austen: 97.14%
- Lewis Carroll: 97.50%
- Mark Twain: 96.00%
- Mary Shelley: 80.00%
- Nathaniel Hawthorne: 96.83%
- Oscar Wilde: 90.20%
- Robert Louis Stevenson: 85.37%
- Rudyard Kipling: 95.00%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 78.70%
- Bram Stoker: 17.51%
- Charles Dickens: 64.00%
- Charlotte Brontë: 1.30%
- H.G. Wells: 32.65%
- H.P. Lovecraft: 71.24%
- Herman Melville: 0.98%
- Jane Austen: 9.53%
- Lewis Carroll: 94.31%
- Mark Twain: 80.74%
- Mary Shelley: 16.02%
- Nathaniel Hawthorne: 20.74%
- Oscar Wilde: 10.94%
- Robert Louis Stevenson: 44.30%
- Rudyard Kipling: 3.98%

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