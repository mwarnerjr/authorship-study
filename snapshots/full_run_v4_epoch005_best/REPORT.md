# Training snapshot: full_run_v4_epoch005_best

- Epoch: 5
- Train loss: 0.1114
- Val loss: 0.2350
- Val accuracy: 93.02%
- Held-out dev accuracy: 40.07%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 88.54%
- Bram Stoker: 88.18%
- Charles Dickens: 97.88%
- Charlotte Brontë: 89.80%
- H.G. Wells: 92.50%
- H.P. Lovecraft: 95.45%
- Herman Melville: 93.20%
- Jane Austen: 97.37%
- Lewis Carroll: 84.62%
- Mark Twain: 91.75%
- Mary Shelley: 87.14%
- Nathaniel Hawthorne: 85.37%
- Oscar Wilde: 96.36%
- Robert Louis Stevenson: 93.02%
- Rudyard Kipling: 97.18%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 84.14%
- Bram Stoker: 36.49%
- Charles Dickens: 59.60%
- Charlotte Brontë: 1.08%
- H.G. Wells: 55.23%
- H.P. Lovecraft: 85.37%
- Herman Melville: 11.03%
- Jane Austen: 39.20%
- Lewis Carroll: 82.93%
- Mark Twain: 65.04%
- Mary Shelley: 2.21%
- Nathaniel Hawthorne: 7.72%
- Oscar Wilde: 18.75%
- Robert Louis Stevenson: 77.47%
- Rudyard Kipling: 93.00%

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