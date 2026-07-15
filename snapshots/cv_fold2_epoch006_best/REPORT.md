# Training snapshot: cv_fold2_epoch006_best

- Epoch: 6
- Train loss: 0.0947
- Val loss: 0.2680
- Val accuracy: 91.83%
- Held-out dev accuracy: 31.48%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 83.90%
- Bram Stoker: 88.98%
- Charles Dickens: 93.97%
- Charlotte Brontë: 96.00%
- H.G. Wells: 83.33%
- H.P. Lovecraft: 95.45%
- Herman Melville: 86.30%
- Jane Austen: 98.65%
- Lewis Carroll: 100.00%
- Mark Twain: 95.83%
- Mary Shelley: 95.89%
- Nathaniel Hawthorne: 96.72%
- Oscar Wilde: 96.30%
- Robert Louis Stevenson: 78.26%
- Rudyard Kipling: 92.68%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 57.99%
- Bram Stoker: 22.06%
- Charles Dickens: 49.75%
- Charlotte Brontë: 1.30%
- H.G. Wells: 34.69%
- H.P. Lovecraft: 78.43%
- Herman Melville: 0.49%
- Jane Austen: 14.81%
- Lewis Carroll: 95.12%
- Mark Twain: 50.92%
- Mary Shelley: 6.63%
- Nathaniel Hawthorne: 48.94%
- Oscar Wilde: 23.44%
- Robert Louis Stevenson: 38.73%
- Rudyard Kipling: 2.11%

## Hyperparameters
```json
{
  "data": {
    "authors_config": "cv_runs_stoker_aug_neural5/fold2/authors.yaml",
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