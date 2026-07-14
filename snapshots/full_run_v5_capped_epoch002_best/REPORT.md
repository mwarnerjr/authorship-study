# Training snapshot: full_run_v5_capped_epoch002_best

- Epoch: 2
- Train loss: 0.8570
- Val loss: 0.6507
- Val accuracy: 77.81%
- Held-out dev accuracy: 32.85%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 74.29%
- Bram Stoker: 61.17%
- Charles Dickens: 91.38%
- Charlotte Brontë: 91.03%
- H.G. Wells: 66.67%
- H.P. Lovecraft: 63.41%
- Herman Melville: 81.48%
- Jane Austen: 88.31%
- Lewis Carroll: 82.98%
- Mark Twain: 91.25%
- Mary Shelley: 76.39%
- Nathaniel Hawthorne: 73.61%
- Oscar Wilde: 83.93%
- Robert Louis Stevenson: 28.57%
- Rudyard Kipling: 83.02%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 75.33%
- Bram Stoker: 6.31%
- Charles Dickens: 62.89%
- Charlotte Brontë: 0.76%
- H.G. Wells: 58.14%
- H.P. Lovecraft: 75.61%
- Herman Melville: 5.75%
- Jane Austen: 25.25%
- Lewis Carroll: 95.12%
- Mark Twain: 82.84%
- Mary Shelley: 7.18%
- Nathaniel Hawthorne: 2.89%
- Oscar Wilde: 4.69%
- Robert Louis Stevenson: 15.74%
- Rudyard Kipling: 61.87%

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