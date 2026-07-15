# Training snapshot: cv_fold0_epoch005_best

- Epoch: 5
- Train loss: 0.2129
- Val loss: 0.3987
- Val accuracy: 86.67%
- Held-out dev accuracy: 48.62%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 79.07%
- Bram Stoker: 88.89%
- Charles Dickens: 78.69%
- Charlotte Brontë: 93.75%
- H.G. Wells: 79.41%
- H.P. Lovecraft: 91.11%
- Herman Melville: 94.52%
- Jane Austen: 96.10%
- Lewis Carroll: 72.73%
- Mark Twain: 83.12%
- Mary Shelley: 91.43%
- Nathaniel Hawthorne: 86.42%
- Oscar Wilde: 78.95%
- Robert Louis Stevenson: 86.57%
- Rudyard Kipling: 95.45%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 74.05%
- Bram Stoker: 19.69%
- Charles Dickens: 33.27%
- Charlotte Brontë: 96.93%
- H.G. Wells: 63.36%
- H.P. Lovecraft: 65.85%
- Herman Melville: 21.38%
- Jane Austen: 54.15%
- Lewis Carroll: 91.67%
- Mark Twain: 9.45%
- Mary Shelley: 17.13%
- Nathaniel Hawthorne: 64.44%
- Oscar Wilde: 4.69%
- Robert Louis Stevenson: 21.78%
- Rudyard Kipling: 80.30%

## Hyperparameters
```json
{
  "data": {
    "authors_config": "cv_runs_stoker_aug_neural5/fold0/authors.yaml",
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