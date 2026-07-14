# Training snapshot: full_run_v5_capped_epoch015_periodic

- Epoch: 15
- Train loss: 0.0524
- Val loss: 0.3642
- Val accuracy: 91.85%
- Held-out dev accuracy: 34.12%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 96.19%
- Bram Stoker: 87.38%
- Charles Dickens: 81.90%
- Charlotte Brontë: 96.15%
- H.G. Wells: 97.78%
- H.P. Lovecraft: 92.68%
- Herman Melville: 92.59%
- Jane Austen: 94.81%
- Lewis Carroll: 93.62%
- Mark Twain: 82.50%
- Mary Shelley: 93.06%
- Nathaniel Hawthorne: 93.06%
- Oscar Wilde: 94.64%
- Robert Louis Stevenson: 95.24%
- Rudyard Kipling: 100.00%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 92.51%
- Bram Stoker: 13.51%
- Charles Dickens: 33.82%
- Charlotte Brontë: 1.19%
- H.G. Wells: 75.58%
- H.P. Lovecraft: 82.93%
- Herman Melville: 7.36%
- Jane Austen: 20.60%
- Lewis Carroll: 88.62%
- Mark Twain: 37.08%
- Mary Shelley: 14.36%
- Nathaniel Hawthorne: 11.58%
- Oscar Wilde: 17.19%
- Robert Louis Stevenson: 89.81%
- Rudyard Kipling: 88.33%

## Hyperparameters
```json
{
  "data": {
    "authors_config": "configs/authors.yaml",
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