# Training snapshot: cv_fold0_epoch003_best

- Epoch: 3
- Train loss: 0.5455
- Val loss: 0.6869
- Val accuracy: 77.58%
- Held-out dev accuracy: 35.15%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 78.02%
- Bram Stoker: 80.82%
- Charles Dickens: 50.40%
- Charlotte Brontë: 67.12%
- H.G. Wells: 52.78%
- H.P. Lovecraft: 96.30%
- Herman Melville: 85.33%
- Jane Austen: 98.73%
- Lewis Carroll: 86.27%
- Mark Twain: 76.47%
- Mary Shelley: 91.23%
- Nathaniel Hawthorne: 73.97%
- Oscar Wilde: 98.33%
- Robert Louis Stevenson: 67.95%
- Rudyard Kipling: 79.69%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 75.41%
- Bram Stoker: 7.24%
- Charles Dickens: 10.05%
- Charlotte Brontë: 51.40%
- H.G. Wells: 27.16%
- H.P. Lovecraft: 92.68%
- Herman Melville: 4.37%
- Jane Austen: 62.46%
- Lewis Carroll: 76.85%
- Mark Twain: 33.19%
- Mary Shelley: 18.23%
- Nathaniel Hawthorne: 50.15%
- Oscar Wilde: 87.50%
- Robert Louis Stevenson: 15.84%
- Rudyard Kipling: 45.81%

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