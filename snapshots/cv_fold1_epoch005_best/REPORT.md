# Training snapshot: cv_fold1_epoch005_best

- Epoch: 5
- Train loss: 0.1704
- Val loss: 0.2909
- Val accuracy: 91.29%
- Held-out dev accuracy: 55.12%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 96.10%
- Bram Stoker: 86.24%
- Charles Dickens: 85.22%
- Charlotte Brontë: 90.00%
- H.G. Wells: 97.87%
- H.P. Lovecraft: 91.11%
- Herman Melville: 90.77%
- Jane Austen: 92.11%
- Lewis Carroll: 85.29%
- Mark Twain: 92.11%
- Mary Shelley: 94.52%
- Nathaniel Hawthorne: 95.89%
- Oscar Wilde: 71.88%
- Robert Louis Stevenson: 95.65%
- Rudyard Kipling: 100.00%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 89.43%
- Bram Stoker: 13.51%
- Charles Dickens: 67.08%
- Charlotte Brontë: 72.39%
- H.G. Wells: 68.02%
- H.P. Lovecraft: 88.57%
- Herman Melville: 18.82%
- Jane Austen: 38.93%
- Lewis Carroll: 93.50%
- Mark Twain: 72.25%
- Mary Shelley: 32.60%
- Nathaniel Hawthorne: 4.50%
- Oscar Wilde: 17.33%
- Robert Louis Stevenson: 87.65%
- Rudyard Kipling: 79.77%

## Hyperparameters
```json
{
  "data": {
    "authors_config": "cv_runs/fold1/authors.yaml",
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