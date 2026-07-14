# Training snapshot: full_run_v5_capped_epoch005_best

- Epoch: 5
- Train loss: 0.1835
- Val loss: 0.3298
- Val accuracy: 87.92%
- Held-out dev accuracy: 40.66%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 93.33%
- Bram Stoker: 86.41%
- Charles Dickens: 86.21%
- Charlotte Brontë: 97.44%
- H.G. Wells: 71.11%
- H.P. Lovecraft: 92.68%
- Herman Melville: 98.77%
- Jane Austen: 97.40%
- Lewis Carroll: 85.11%
- Mark Twain: 90.00%
- Mary Shelley: 77.78%
- Nathaniel Hawthorne: 72.22%
- Oscar Wilde: 82.14%
- Robert Louis Stevenson: 83.33%
- Rudyard Kipling: 94.34%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 94.27%
- Bram Stoker: 6.76%
- Charles Dickens: 50.27%
- Charlotte Brontë: 1.95%
- H.G. Wells: 47.09%
- H.P. Lovecraft: 90.24%
- Herman Melville: 41.84%
- Jane Austen: 60.80%
- Lewis Carroll: 91.87%
- Mark Twain: 68.43%
- Mary Shelley: 2.76%
- Nathaniel Hawthorne: 0.00%
- Oscar Wilde: 4.69%
- Robert Louis Stevenson: 71.60%
- Rudyard Kipling: 73.54%

## Hyperparameters
```json
{
  "data": {
    "authors_config": "configs/authors.yaml",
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