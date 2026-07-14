# Training snapshot: cv_fold0_epoch005_best

- Epoch: 5
- Train loss: 0.2069
- Val loss: 0.3764
- Val accuracy: 87.70%
- Held-out dev accuracy: 47.04%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 82.42%
- Bram Stoker: 82.19%
- Charles Dickens: 79.20%
- Charlotte Brontë: 87.67%
- H.G. Wells: 94.44%
- H.P. Lovecraft: 83.33%
- Herman Melville: 93.33%
- Jane Austen: 93.67%
- Lewis Carroll: 88.24%
- Mark Twain: 94.12%
- Mary Shelley: 82.46%
- Nathaniel Hawthorne: 72.60%
- Oscar Wilde: 98.33%
- Robert Louis Stevenson: 96.15%
- Rudyard Kipling: 98.44%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 82.70%
- Bram Stoker: 9.76%
- Charles Dickens: 22.85%
- Charlotte Brontë: 80.24%
- H.G. Wells: 68.10%
- H.P. Lovecraft: 82.93%
- Herman Melville: 7.82%
- Jane Austen: 35.88%
- Lewis Carroll: 88.89%
- Mark Twain: 64.40%
- Mary Shelley: 14.36%
- Nathaniel Hawthorne: 55.62%
- Oscar Wilde: 32.81%
- Robert Louis Stevenson: 34.65%
- Rudyard Kipling: 75.37%

## Hyperparameters
```json
{
  "data": {
    "authors_config": "cv_runs/fold0/authors.yaml",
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