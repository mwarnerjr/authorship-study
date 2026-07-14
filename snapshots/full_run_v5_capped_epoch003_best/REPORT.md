# Training snapshot: full_run_v5_capped_epoch003_best

- Epoch: 3
- Train loss: 0.5041
- Val loss: 0.4220
- Val accuracy: 86.42%
- Held-out dev accuracy: 38.40%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 77.14%
- Bram Stoker: 76.70%
- Charles Dickens: 86.21%
- Charlotte Brontë: 96.15%
- H.G. Wells: 80.00%
- H.P. Lovecraft: 87.80%
- Herman Melville: 91.36%
- Jane Austen: 89.61%
- Lewis Carroll: 87.23%
- Mark Twain: 88.75%
- Mary Shelley: 93.06%
- Nathaniel Hawthorne: 87.50%
- Oscar Wilde: 87.50%
- Robert Louis Stevenson: 78.57%
- Rudyard Kipling: 92.45%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 82.38%
- Bram Stoker: 14.86%
- Charles Dickens: 46.62%
- Charlotte Brontë: 1.19%
- H.G. Wells: 56.98%
- H.P. Lovecraft: 90.24%
- Herman Melville: 18.16%
- Jane Austen: 38.21%
- Lewis Carroll: 92.68%
- Mark Twain: 71.19%
- Mary Shelley: 22.65%
- Nathaniel Hawthorne: 6.43%
- Oscar Wilde: 10.94%
- Robert Louis Stevenson: 71.91%
- Rudyard Kipling: 77.82%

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