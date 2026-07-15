# Training snapshot: cv_fold1_epoch008_best

- Epoch: 8
- Train loss: 0.0656
- Val loss: 0.3067
- Val accuracy: 90.65%
- Held-out dev accuracy: 59.30%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 96.51%
- Bram Stoker: 89.23%
- Charles Dickens: 91.41%
- Charlotte Brontë: 96.15%
- H.G. Wells: 74.19%
- H.P. Lovecraft: 100.00%
- Herman Melville: 94.44%
- Jane Austen: 91.67%
- Lewis Carroll: 74.29%
- Mark Twain: 93.67%
- Mary Shelley: 91.78%
- Nathaniel Hawthorne: 77.03%
- Oscar Wilde: 86.36%
- Robert Louis Stevenson: 87.76%
- Rudyard Kipling: 98.46%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 92.38%
- Bram Stoker: 10.81%
- Charles Dickens: 84.40%
- Charlotte Brontë: 78.88%
- H.G. Wells: 44.77%
- H.P. Lovecraft: 87.14%
- Herman Melville: 16.72%
- Jane Austen: 47.10%
- Lewis Carroll: 89.43%
- Mark Twain: 74.58%
- Mary Shelley: 9.94%
- Nathaniel Hawthorne: 0.96%
- Oscar Wilde: 25.78%
- Robert Louis Stevenson: 86.42%
- Rudyard Kipling: 80.54%

## Hyperparameters
```json
{
  "data": {
    "authors_config": "cv_runs_stoker_aug_neural5/fold1/authors.yaml",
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