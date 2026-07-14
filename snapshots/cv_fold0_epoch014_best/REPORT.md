# Training snapshot: cv_fold0_epoch014_best

- Epoch: 14
- Train loss: 0.0236
- Val loss: 0.2367
- Val accuracy: 93.47%
- Held-out dev accuracy: 47.51%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 85.71%
- Bram Stoker: 86.30%
- Charles Dickens: 94.40%
- Charlotte Brontë: 91.78%
- H.G. Wells: 94.44%
- H.P. Lovecraft: 92.59%
- Herman Melville: 94.67%
- Jane Austen: 100.00%
- Lewis Carroll: 94.12%
- Mark Twain: 92.65%
- Mary Shelley: 94.74%
- Nathaniel Hawthorne: 95.89%
- Oscar Wilde: 91.67%
- Robert Louis Stevenson: 96.15%
- Rudyard Kipling: 98.44%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 82.43%
- Bram Stoker: 13.70%
- Charles Dickens: 57.04%
- Charlotte Brontë: 66.09%
- H.G. Wells: 57.76%
- H.P. Lovecraft: 75.61%
- Herman Melville: 10.11%
- Jane Austen: 31.89%
- Lewis Carroll: 94.44%
- Mark Twain: 23.08%
- Mary Shelley: 32.60%
- Nathaniel Hawthorne: 83.89%
- Oscar Wilde: 15.62%
- Robert Louis Stevenson: 47.52%
- Rudyard Kipling: 75.37%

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