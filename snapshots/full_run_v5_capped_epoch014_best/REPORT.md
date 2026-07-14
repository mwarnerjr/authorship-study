# Training snapshot: full_run_v5_capped_epoch014_best

- Epoch: 14
- Train loss: 0.0249
- Val loss: 0.2938
- Val accuracy: 92.98%
- Held-out dev accuracy: 37.64%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 95.24%
- Bram Stoker: 88.35%
- Charles Dickens: 97.41%
- Charlotte Brontë: 100.00%
- H.G. Wells: 82.22%
- H.P. Lovecraft: 85.37%
- Herman Melville: 91.36%
- Jane Austen: 100.00%
- Lewis Carroll: 97.87%
- Mark Twain: 95.00%
- Mary Shelley: 94.44%
- Nathaniel Hawthorne: 84.72%
- Oscar Wilde: 89.29%
- Robert Louis Stevenson: 95.24%
- Rudyard Kipling: 88.68%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 87.22%
- Bram Stoker: 22.07%
- Charles Dickens: 57.77%
- Charlotte Brontë: 3.47%
- H.G. Wells: 28.49%
- H.P. Lovecraft: 68.29%
- Herman Melville: 8.28%
- Jane Austen: 21.59%
- Lewis Carroll: 95.93%
- Mark Twain: 56.14%
- Mary Shelley: 28.73%
- Nathaniel Hawthorne: 4.82%
- Oscar Wilde: 3.12%
- Robert Louis Stevenson: 90.43%
- Rudyard Kipling: 82.88%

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