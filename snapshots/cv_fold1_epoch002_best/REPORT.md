# Training snapshot: cv_fold1_epoch002_best

- Epoch: 2
- Train loss: 0.9206
- Val loss: 0.7764
- Val accuracy: 76.03%
- Held-out dev accuracy: 49.61%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 87.01%
- Bram Stoker: 62.39%
- Charles Dickens: 86.96%
- Charlotte Brontë: 86.25%
- H.G. Wells: 53.19%
- H.P. Lovecraft: 68.89%
- Herman Melville: 84.62%
- Jane Austen: 80.26%
- Lewis Carroll: 85.29%
- Mark Twain: 90.79%
- Mary Shelley: 84.93%
- Nathaniel Hawthorne: 39.73%
- Oscar Wilde: 81.25%
- Robert Louis Stevenson: 80.43%
- Rudyard Kipling: 66.22%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 83.54%
- Bram Stoker: 5.41%
- Charles Dickens: 63.29%
- Charlotte Brontë: 75.83%
- H.G. Wells: 23.26%
- H.P. Lovecraft: 91.43%
- Herman Melville: 21.60%
- Jane Austen: 32.65%
- Lewis Carroll: 94.31%
- Mark Twain: 80.93%
- Mary Shelley: 11.05%
- Nathaniel Hawthorne: 0.00%
- Oscar Wilde: 3.11%
- Robert Louis Stevenson: 66.05%
- Rudyard Kipling: 47.08%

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