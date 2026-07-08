# Training snapshot: full_run_v4_epoch006_best

- Epoch: 6
- Train loss: 0.0892
- Val loss: 0.2016
- Val accuracy: 93.86%
- Held-out dev accuracy: 40.90%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 88.54%
- Bram Stoker: 89.09%
- Charles Dickens: 96.55%
- Charlotte Brontë: 95.92%
- H.G. Wells: 97.50%
- H.P. Lovecraft: 97.73%
- Herman Melville: 95.92%
- Jane Austen: 99.12%
- Lewis Carroll: 100.00%
- Mark Twain: 90.72%
- Mary Shelley: 92.86%
- Nathaniel Hawthorne: 91.46%
- Oscar Wilde: 80.00%
- Robert Louis Stevenson: 88.37%
- Rudyard Kipling: 91.55%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 91.19%
- Bram Stoker: 25.23%
- Charles Dickens: 58.50%
- Charlotte Brontë: 2.49%
- H.G. Wells: 74.42%
- H.P. Lovecraft: 87.80%
- Herman Melville: 12.87%
- Jane Austen: 48.84%
- Lewis Carroll: 93.50%
- Mark Twain: 58.26%
- Mary Shelley: 17.13%
- Nathaniel Hawthorne: 4.82%
- Oscar Wilde: 0.00%
- Robert Louis Stevenson: 78.09%
- Rudyard Kipling: 85.21%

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