# Training snapshot: cv_fold0_epoch007_best

- Epoch: 7
- Train loss: 0.0741
- Val loss: 0.3013
- Val accuracy: 91.67%
- Held-out dev accuracy: 49.11%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 85.71%
- Bram Stoker: 79.45%
- Charles Dickens: 92.00%
- Charlotte Brontë: 93.15%
- H.G. Wells: 94.44%
- H.P. Lovecraft: 77.78%
- Herman Melville: 98.67%
- Jane Austen: 97.47%
- Lewis Carroll: 94.12%
- Mark Twain: 91.18%
- Mary Shelley: 89.47%
- Nathaniel Hawthorne: 94.52%
- Oscar Wilde: 91.67%
- Robert Louis Stevenson: 96.15%
- Rudyard Kipling: 98.44%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 79.46%
- Bram Stoker: 6.61%
- Charles Dickens: 43.14%
- Charlotte Brontë: 91.59%
- H.G. Wells: 56.03%
- H.P. Lovecraft: 51.22%
- Herman Melville: 27.36%
- Jane Austen: 21.26%
- Lewis Carroll: 91.67%
- Mark Twain: 30.33%
- Mary Shelley: 19.34%
- Nathaniel Hawthorne: 74.16%
- Oscar Wilde: 17.19%
- Robert Louis Stevenson: 36.63%
- Rudyard Kipling: 87.19%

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