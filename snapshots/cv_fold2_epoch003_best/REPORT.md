# Training snapshot: cv_fold2_epoch003_best

- Epoch: 3
- Train loss: 0.4437
- Val loss: 0.4680
- Val accuracy: 85.93%
- Held-out dev accuracy: 27.46%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 91.59%
- Bram Stoker: 76.19%
- Charles Dickens: 88.00%
- Charlotte Brontë: 96.05%
- H.G. Wells: 63.89%
- H.P. Lovecraft: 64.29%
- Herman Melville: 85.06%
- Jane Austen: 92.86%
- Lewis Carroll: 100.00%
- Mark Twain: 90.67%
- Mary Shelley: 76.92%
- Nathaniel Hawthorne: 95.24%
- Oscar Wilde: 86.27%
- Robert Louis Stevenson: 63.41%
- Rudyard Kipling: 97.50%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 79.88%
- Bram Stoker: 29.02%
- Charles Dickens: 36.92%
- Charlotte Brontë: 1.95%
- H.G. Wells: 14.29%
- H.P. Lovecraft: 73.20%
- Herman Melville: 0.49%
- Jane Austen: 4.67%
- Lewis Carroll: 92.68%
- Mark Twain: 65.16%
- Mary Shelley: 19.89%
- Nathaniel Hawthorne: 28.72%
- Oscar Wilde: 20.31%
- Robert Louis Stevenson: 27.09%
- Rudyard Kipling: 2.34%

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