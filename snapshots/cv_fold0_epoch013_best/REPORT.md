# Training snapshot: cv_fold0_epoch013_best

- Epoch: 13
- Train loss: 0.0232
- Val loss: 0.3145
- Val accuracy: 93.09%
- Held-out dev accuracy: 45.78%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 84.62%
- Bram Stoker: 87.67%
- Charles Dickens: 93.60%
- Charlotte Brontë: 93.15%
- H.G. Wells: 94.44%
- H.P. Lovecraft: 94.44%
- Herman Melville: 96.00%
- Jane Austen: 100.00%
- Lewis Carroll: 92.16%
- Mark Twain: 89.71%
- Mary Shelley: 100.00%
- Nathaniel Hawthorne: 94.52%
- Oscar Wilde: 91.67%
- Robert Louis Stevenson: 91.03%
- Rudyard Kipling: 96.88%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 74.59%
- Bram Stoker: 19.69%
- Charles Dickens: 42.96%
- Charlotte Brontë: 69.69%
- H.G. Wells: 60.34%
- H.P. Lovecraft: 82.93%
- Herman Melville: 15.86%
- Jane Austen: 30.56%
- Lewis Carroll: 90.74%
- Mark Twain: 20.88%
- Mary Shelley: 25.97%
- Nathaniel Hawthorne: 73.25%
- Oscar Wilde: 25.00%
- Robert Louis Stevenson: 24.75%
- Rudyard Kipling: 78.82%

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