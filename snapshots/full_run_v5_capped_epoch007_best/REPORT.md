# Training snapshot: full_run_v5_capped_epoch007_best

- Epoch: 7
- Train loss: 0.1007
- Val loss: 0.2977
- Val accuracy: 91.01%
- Held-out dev accuracy: 36.44%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 92.38%
- Bram Stoker: 85.44%
- Charles Dickens: 92.24%
- Charlotte Brontë: 97.44%
- H.G. Wells: 84.44%
- H.P. Lovecraft: 95.12%
- Herman Melville: 92.59%
- Jane Austen: 100.00%
- Lewis Carroll: 89.36%
- Mark Twain: 77.50%
- Mary Shelley: 87.50%
- Nathaniel Hawthorne: 90.28%
- Oscar Wilde: 96.43%
- Robert Louis Stevenson: 97.62%
- Rudyard Kipling: 90.57%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 86.34%
- Bram Stoker: 7.21%
- Charles Dickens: 50.82%
- Charlotte Brontë: 1.74%
- H.G. Wells: 50.00%
- H.P. Lovecraft: 92.68%
- Herman Melville: 13.79%
- Jane Austen: 43.52%
- Lewis Carroll: 94.31%
- Mark Twain: 38.35%
- Mary Shelley: 6.08%
- Nathaniel Hawthorne: 8.68%
- Oscar Wilde: 23.44%
- Robert Louis Stevenson: 94.44%
- Rudyard Kipling: 77.43%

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