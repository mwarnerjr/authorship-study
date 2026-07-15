# Training snapshot: cv_fold1_epoch005_best

- Epoch: 5
- Train loss: 0.1822
- Val loss: 0.3862
- Val accuracy: 88.57%
- Held-out dev accuracy: 53.76%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 97.67%
- Bram Stoker: 93.85%
- Charles Dickens: 92.97%
- Charlotte Brontë: 88.46%
- H.G. Wells: 45.16%
- H.P. Lovecraft: 86.05%
- Herman Melville: 95.83%
- Jane Austen: 91.67%
- Lewis Carroll: 100.00%
- Mark Twain: 73.42%
- Mary Shelley: 93.15%
- Nathaniel Hawthorne: 83.78%
- Oscar Wilde: 77.27%
- Robert Louis Stevenson: 81.63%
- Rudyard Kipling: 93.85%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 91.40%
- Bram Stoker: 40.54%
- Charles Dickens: 90.13%
- Charlotte Brontë: 65.39%
- H.G. Wells: 23.26%
- H.P. Lovecraft: 80.00%
- Herman Melville: 22.53%
- Jane Austen: 39.09%
- Lewis Carroll: 90.24%
- Mark Twain: 22.46%
- Mary Shelley: 15.47%
- Nathaniel Hawthorne: 0.96%
- Oscar Wilde: 13.33%
- Robert Louis Stevenson: 68.21%
- Rudyard Kipling: 67.32%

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