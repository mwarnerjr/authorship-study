# Training snapshot: cv_fold1_epoch020_final

- Epoch: 20
- Train loss: 0.0378
- Val loss: 0.2990
- Val accuracy: 92.66%
- Held-out dev accuracy: 54.52%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 90.91%
- Bram Stoker: 91.74%
- Charles Dickens: 89.57%
- Charlotte Brontë: 88.75%
- H.G. Wells: 82.98%
- H.P. Lovecraft: 97.78%
- Herman Melville: 89.23%
- Jane Austen: 97.37%
- Lewis Carroll: 91.18%
- Mark Twain: 89.47%
- Mary Shelley: 98.63%
- Nathaniel Hawthorne: 90.41%
- Oscar Wilde: 100.00%
- Robert Louis Stevenson: 97.83%
- Rudyard Kipling: 100.00%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 90.17%
- Bram Stoker: 16.22%
- Charles Dickens: 76.60%
- Charlotte Brontë: 62.72%
- H.G. Wells: 37.21%
- H.P. Lovecraft: 94.29%
- Herman Melville: 0.70%
- Jane Austen: 38.62%
- Lewis Carroll: 95.93%
- Mark Twain: 70.97%
- Mary Shelley: 34.81%
- Nathaniel Hawthorne: 6.75%
- Oscar Wilde: 56.44%
- Robert Louis Stevenson: 87.04%
- Rudyard Kipling: 80.93%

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