# Training snapshot: cv_fold2_epoch002_best

- Epoch: 2
- Train loss: 0.8147
- Val loss: 0.6583
- Val accuracy: 79.34%
- Held-out dev accuracy: 24.15%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 81.31%
- Bram Stoker: 63.10%
- Charles Dickens: 79.20%
- Charlotte Brontë: 88.16%
- H.G. Wells: 55.56%
- H.P. Lovecraft: 64.29%
- Herman Melville: 83.91%
- Jane Austen: 95.71%
- Lewis Carroll: 97.50%
- Mark Twain: 96.00%
- Mary Shelley: 53.85%
- Nathaniel Hawthorne: 82.54%
- Oscar Wilde: 84.31%
- Robert Louis Stevenson: 58.54%
- Rudyard Kipling: 92.50%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 65.09%
- Bram Stoker: 14.39%
- Charles Dickens: 26.86%
- Charlotte Brontë: 0.98%
- H.G. Wells: 18.37%
- H.P. Lovecraft: 73.86%
- Herman Melville: 0.98%
- Jane Austen: 8.11%
- Lewis Carroll: 95.12%
- Mark Twain: 81.07%
- Mary Shelley: 2.21%
- Nathaniel Hawthorne: 16.13%
- Oscar Wilde: 9.38%
- Robert Louis Stevenson: 25.57%
- Rudyard Kipling: 4.92%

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