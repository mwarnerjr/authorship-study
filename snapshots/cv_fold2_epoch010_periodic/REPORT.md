# Training snapshot: cv_fold2_epoch010_periodic

- Epoch: 10
- Train loss: 0.0528
- Val loss: 0.4373
- Val accuracy: 90.72%
- Held-out dev accuracy: 32.31%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 91.59%
- Bram Stoker: 78.57%
- Charles Dickens: 84.80%
- Charlotte Brontë: 93.42%
- H.G. Wells: 91.67%
- H.P. Lovecraft: 95.24%
- Herman Melville: 94.25%
- Jane Austen: 95.71%
- Lewis Carroll: 100.00%
- Mark Twain: 94.67%
- Mary Shelley: 86.15%
- Nathaniel Hawthorne: 98.41%
- Oscar Wilde: 86.27%
- Robert Louis Stevenson: 82.93%
- Rudyard Kipling: 97.50%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 77.51%
- Bram Stoker: 11.99%
- Charles Dickens: 48.97%
- Charlotte Brontë: 0.87%
- H.G. Wells: 35.71%
- H.P. Lovecraft: 73.86%
- Herman Melville: 0.98%
- Jane Austen: 9.53%
- Lewis Carroll: 95.12%
- Mark Twain: 52.09%
- Mary Shelley: 9.39%
- Nathaniel Hawthorne: 42.20%
- Oscar Wilde: 21.88%
- Robert Louis Stevenson: 49.11%
- Rudyard Kipling: 23.89%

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