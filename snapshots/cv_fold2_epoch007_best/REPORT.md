# Training snapshot: cv_fold2_epoch007_best

- Epoch: 7
- Train loss: 0.0954
- Val loss: 0.2415
- Val accuracy: 92.21%
- Held-out dev accuracy: 27.66%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 97.46%
- Bram Stoker: 93.70%
- Charles Dickens: 93.97%
- Charlotte Brontë: 89.33%
- H.G. Wells: 83.33%
- H.P. Lovecraft: 93.18%
- Herman Melville: 91.78%
- Jane Austen: 97.30%
- Lewis Carroll: 100.00%
- Mark Twain: 80.56%
- Mary Shelley: 89.04%
- Nathaniel Hawthorne: 98.36%
- Oscar Wilde: 96.30%
- Robert Louis Stevenson: 82.61%
- Rudyard Kipling: 87.80%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 85.80%
- Bram Stoker: 32.61%
- Charles Dickens: 40.26%
- Charlotte Brontë: 1.74%
- H.G. Wells: 18.88%
- H.P. Lovecraft: 67.32%
- Herman Melville: 0.98%
- Jane Austen: 15.82%
- Lewis Carroll: 95.93%
- Mark Twain: 23.12%
- Mary Shelley: 8.29%
- Nathaniel Hawthorne: 32.62%
- Oscar Wilde: 35.94%
- Robert Louis Stevenson: 49.37%
- Rudyard Kipling: 10.30%

## Hyperparameters
```json
{
  "data": {
    "authors_config": "cv_runs_stoker_aug/fold2/authors.yaml",
    "chunk_size_tokens": 300,
    "max_excerpts_per_work": 400,
    "max_vocab_size": 20000,
    "processed_dir": "data/processed",
    "val_fraction": 0.1
  },
  "delexicalize": false,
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
  "shortcut_vocab_size": 0,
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
  "git_commit": "b25d846ffc714bee911577c0939125e06f63e7cd",
  "platform": "Linux-5.15.0-185-generic-x86_64-with-glibc2.35",
  "python_version": "3.10.12",
  "torch_version": "2.3.1+rocm5.7"
}
```