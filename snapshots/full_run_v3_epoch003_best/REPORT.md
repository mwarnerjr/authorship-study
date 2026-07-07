# Training snapshot: full_run_v3_epoch003_best

- Epoch: 3
- Train loss: 0.3123
- Val loss: 0.3285
- Val accuracy: 89.87%
- Held-out test accuracy: 41.27%

## Per-author validation accuracy
- Arthur Conan Doyle: 78.38%
- Bram Stoker: 77.22%
- Charles Dickens: 96.57%
- Charlotte Brontë: 95.38%
- H.G. Wells: 62.00%
- H.P. Lovecraft: 78.57%
- Herman Melville: 91.55%
- Jane Austen: 93.24%
- Lewis Carroll: 97.87%
- Mark Twain: 89.51%
- Mary Shelley: 83.33%
- Nathaniel Hawthorne: 96.38%
- Oscar Wilde: 89.66%
- Robert Louis Stevenson: 89.23%
- Rudyard Kipling: 91.25%

## Per-author held-out test accuracy
- Arthur Conan Doyle: 86.78%
- Bram Stoker: 38.29%
- Charles Dickens: 60.69%
- Charlotte Brontë: 3.36%
- H.G. Wells: 31.40%
- H.P. Lovecraft: 68.29%
- Herman Melville: 17.01%
- Jane Austen: 32.23%
- Lewis Carroll: 96.75%
- Mark Twain: 55.30%
- Mary Shelley: 30.39%
- Nathaniel Hawthorne: 22.51%
- Oscar Wilde: 7.81%
- Robert Louis Stevenson: 87.04%
- Rudyard Kipling: 80.93%

## Hyperparameters
```json
{
  "data": {
    "authors_config": "configs/authors.yaml",
    "chunk_size_tokens": 300,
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
  "git_commit": "809ca8f4397dcff7ae7041a26dc9bf81156e8aaf",
  "platform": "Linux-5.15.0-185-generic-x86_64-with-glibc2.35",
  "python_version": "3.10.12",
  "torch_version": "2.3.1+rocm5.7"
}
```