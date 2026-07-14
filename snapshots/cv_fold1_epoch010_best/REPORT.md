# Training snapshot: cv_fold1_epoch010_best

- Epoch: 10
- Train loss: 0.0516
- Val loss: 0.3015
- Val accuracy: 92.47%
- Held-out dev accuracy: 56.84%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 89.61%
- Bram Stoker: 94.50%
- Charles Dickens: 80.00%
- Charlotte Brontë: 88.75%
- H.G. Wells: 93.62%
- H.P. Lovecraft: 93.33%
- Herman Melville: 96.92%
- Jane Austen: 97.37%
- Lewis Carroll: 100.00%
- Mark Twain: 93.42%
- Mary Shelley: 94.52%
- Nathaniel Hawthorne: 94.52%
- Oscar Wilde: 87.50%
- Robert Louis Stevenson: 91.30%
- Rudyard Kipling: 100.00%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 86.98%
- Bram Stoker: 27.93%
- Charles Dickens: 66.11%
- Charlotte Brontë: 73.28%
- H.G. Wells: 54.65%
- H.P. Lovecraft: 87.14%
- Herman Melville: 17.65%
- Jane Austen: 64.68%
- Lewis Carroll: 97.56%
- Mark Twain: 73.73%
- Mary Shelley: 22.65%
- Nathaniel Hawthorne: 7.07%
- Oscar Wilde: 14.67%
- Robert Louis Stevenson: 74.07%
- Rudyard Kipling: 85.60%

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