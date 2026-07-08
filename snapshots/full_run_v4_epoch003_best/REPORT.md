# Training snapshot: full_run_v4_epoch003_best

- Epoch: 3
- Train loss: 0.2946
- Val loss: 0.3027
- Val accuracy: 91.06%
- Held-out dev accuracy: 39.31%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 88.54%
- Bram Stoker: 80.00%
- Charles Dickens: 97.61%
- Charlotte Brontë: 95.24%
- H.G. Wells: 70.00%
- H.P. Lovecraft: 88.64%
- Herman Melville: 92.52%
- Jane Austen: 97.37%
- Lewis Carroll: 94.87%
- Mark Twain: 97.94%
- Mary Shelley: 88.57%
- Nathaniel Hawthorne: 65.85%
- Oscar Wilde: 92.73%
- Robert Louis Stevenson: 95.35%
- Rudyard Kipling: 84.51%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 91.63%
- Bram Stoker: 13.06%
- Charles Dickens: 75.32%
- Charlotte Brontë: 1.52%
- H.G. Wells: 43.02%
- H.P. Lovecraft: 70.73%
- Herman Melville: 14.25%
- Jane Austen: 24.58%
- Lewis Carroll: 91.87%
- Mark Twain: 74.36%
- Mary Shelley: 4.42%
- Nathaniel Hawthorne: 1.61%
- Oscar Wilde: 0.00%
- Robert Louis Stevenson: 77.16%
- Rudyard Kipling: 69.65%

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