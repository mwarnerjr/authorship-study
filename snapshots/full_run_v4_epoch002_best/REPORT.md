# Training snapshot: full_run_v4_epoch002_best

- Epoch: 2
- Train loss: 0.5595
- Val loss: 0.4429
- Val accuracy: 86.81%
- Held-out dev accuracy: 33.72%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 71.88%
- Bram Stoker: 69.09%
- Charles Dickens: 97.08%
- Charlotte Brontë: 92.52%
- H.G. Wells: 30.00%
- H.P. Lovecraft: 95.45%
- Herman Melville: 88.44%
- Jane Austen: 100.00%
- Lewis Carroll: 100.00%
- Mark Twain: 80.41%
- Mary Shelley: 77.14%
- Nathaniel Hawthorne: 93.90%
- Oscar Wilde: 80.00%
- Robert Louis Stevenson: 76.74%
- Rudyard Kipling: 84.51%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 72.69%
- Bram Stoker: 7.21%
- Charles Dickens: 73.67%
- Charlotte Brontë: 0.11%
- H.G. Wells: 26.74%
- H.P. Lovecraft: 82.93%
- Herman Melville: 9.43%
- Jane Austen: 66.11%
- Lewis Carroll: 87.80%
- Mark Twain: 44.07%
- Mary Shelley: 8.84%
- Nathaniel Hawthorne: 4.18%
- Oscar Wilde: 0.00%
- Robert Louis Stevenson: 46.60%
- Rudyard Kipling: 58.37%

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
  "git_commit": "406ac926659d0fc9264c28ff9b654e00b5a64b0e",
  "platform": "Linux-5.15.0-185-generic-x86_64-with-glibc2.35",
  "python_version": "3.10.12",
  "torch_version": "2.3.1+rocm5.7"
}
```