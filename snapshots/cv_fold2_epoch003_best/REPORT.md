# Training snapshot: cv_fold2_epoch003_best

- Epoch: 3
- Train loss: 0.4337
- Val loss: 0.4302
- Val accuracy: 86.92%
- Held-out dev accuracy: 28.38%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 88.98%
- Bram Stoker: 81.10%
- Charles Dickens: 93.97%
- Charlotte Brontë: 86.67%
- H.G. Wells: 52.78%
- H.P. Lovecraft: 93.18%
- Herman Melville: 65.75%
- Jane Austen: 98.65%
- Lewis Carroll: 90.00%
- Mark Twain: 90.28%
- Mary Shelley: 93.15%
- Nathaniel Hawthorne: 91.80%
- Oscar Wilde: 98.15%
- Robert Louis Stevenson: 84.78%
- Rudyard Kipling: 80.49%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 83.43%
- Bram Stoker: 13.19%
- Charles Dickens: 45.43%
- Charlotte Brontë: 0.65%
- H.G. Wells: 6.12%
- H.P. Lovecraft: 74.51%
- Herman Melville: 0.00%
- Jane Austen: 13.79%
- Lewis Carroll: 60.98%
- Mark Twain: 52.09%
- Mary Shelley: 19.34%
- Nathaniel Hawthorne: 23.05%
- Oscar Wilde: 18.75%
- Robert Louis Stevenson: 62.53%
- Rudyard Kipling: 0.94%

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