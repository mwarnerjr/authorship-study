# Training snapshot: cv_fold2_epoch017_best

- Epoch: 17
- Train loss: 0.0355
- Val loss: 0.2987
- Val accuracy: 92.81%
- Held-out dev accuracy: 30.13%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 97.20%
- Bram Stoker: 79.76%
- Charles Dickens: 90.40%
- Charlotte Brontë: 90.79%
- H.G. Wells: 94.44%
- H.P. Lovecraft: 100.00%
- Herman Melville: 93.10%
- Jane Austen: 98.57%
- Lewis Carroll: 97.50%
- Mark Twain: 96.00%
- Mary Shelley: 92.31%
- Nathaniel Hawthorne: 90.48%
- Oscar Wilde: 90.20%
- Robert Louis Stevenson: 92.68%
- Rudyard Kipling: 97.50%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 90.53%
- Bram Stoker: 20.14%
- Charles Dickens: 40.40%
- Charlotte Brontë: 0.54%
- H.G. Wells: 27.04%
- H.P. Lovecraft: 76.47%
- Herman Melville: 1.71%
- Jane Austen: 18.86%
- Lewis Carroll: 93.50%
- Mark Twain: 63.65%
- Mary Shelley: 18.78%
- Nathaniel Hawthorne: 11.52%
- Oscar Wilde: 40.62%
- Robert Louis Stevenson: 60.51%
- Rudyard Kipling: 5.62%

## Hyperparameters
```json
{
  "data": {
    "authors_config": "cv_runs/fold2/authors.yaml",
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