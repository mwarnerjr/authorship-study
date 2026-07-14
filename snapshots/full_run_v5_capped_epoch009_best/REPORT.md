# Training snapshot: full_run_v5_capped_epoch009_best

- Epoch: 9
- Train loss: 0.0388
- Val loss: 0.2658
- Val accuracy: 92.88%
- Held-out dev accuracy: 41.94%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 92.38%
- Bram Stoker: 85.44%
- Charles Dickens: 93.97%
- Charlotte Brontë: 97.44%
- H.G. Wells: 95.56%
- H.P. Lovecraft: 97.56%
- Herman Melville: 91.36%
- Jane Austen: 97.40%
- Lewis Carroll: 95.74%
- Mark Twain: 92.50%
- Mary Shelley: 93.06%
- Nathaniel Hawthorne: 84.72%
- Oscar Wilde: 96.43%
- Robert Louis Stevenson: 95.24%
- Rudyard Kipling: 92.45%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 83.70%
- Bram Stoker: 12.16%
- Charles Dickens: 64.17%
- Charlotte Brontë: 1.08%
- H.G. Wells: 70.35%
- H.P. Lovecraft: 80.49%
- Herman Melville: 7.36%
- Jane Austen: 63.46%
- Lewis Carroll: 95.93%
- Mark Twain: 73.52%
- Mary Shelley: 10.50%
- Nathaniel Hawthorne: 2.25%
- Oscar Wilde: 12.50%
- Robert Louis Stevenson: 82.41%
- Rudyard Kipling: 80.93%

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