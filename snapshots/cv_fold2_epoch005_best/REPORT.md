# Training snapshot: cv_fold2_epoch005_best

- Epoch: 5
- Train loss: 0.2515
- Val loss: 0.3629
- Val accuracy: 89.12%
- Held-out dev accuracy: 29.10%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 85.05%
- Bram Stoker: 78.57%
- Charles Dickens: 84.00%
- Charlotte Brontë: 94.74%
- H.G. Wells: 91.67%
- H.P. Lovecraft: 100.00%
- Herman Melville: 90.80%
- Jane Austen: 95.71%
- Lewis Carroll: 92.50%
- Mark Twain: 97.33%
- Mary Shelley: 89.23%
- Nathaniel Hawthorne: 84.13%
- Oscar Wilde: 86.27%
- Robert Louis Stevenson: 85.37%
- Rudyard Kipling: 95.00%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 68.64%
- Bram Stoker: 28.78%
- Charles Dickens: 39.33%
- Charlotte Brontë: 1.08%
- H.G. Wells: 55.61%
- H.P. Lovecraft: 88.89%
- Herman Melville: 1.22%
- Jane Austen: 4.87%
- Lewis Carroll: 93.50%
- Mark Twain: 64.99%
- Mary Shelley: 16.02%
- Nathaniel Hawthorne: 13.83%
- Oscar Wilde: 10.94%
- Robert Louis Stevenson: 50.89%
- Rudyard Kipling: 1.17%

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