# Training snapshot: full_run_v4_epoch004_best

- Epoch: 4
- Train loss: 0.1800
- Val loss: 0.2691
- Val accuracy: 92.56%
- Held-out dev accuracy: 34.09%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 83.33%
- Bram Stoker: 83.64%
- Charles Dickens: 93.90%
- Charlotte Brontë: 95.92%
- H.G. Wells: 87.50%
- H.P. Lovecraft: 81.82%
- Herman Melville: 93.20%
- Jane Austen: 98.25%
- Lewis Carroll: 100.00%
- Mark Twain: 96.91%
- Mary Shelley: 98.57%
- Nathaniel Hawthorne: 87.80%
- Oscar Wilde: 98.18%
- Robert Louis Stevenson: 76.74%
- Rudyard Kipling: 98.59%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 72.25%
- Bram Stoker: 31.53%
- Charles Dickens: 42.78%
- Charlotte Brontë: 1.74%
- H.G. Wells: 44.77%
- H.P. Lovecraft: 63.41%
- Herman Melville: 11.49%
- Jane Austen: 18.94%
- Lewis Carroll: 92.68%
- Mark Twain: 67.80%
- Mary Shelley: 23.20%
- Nathaniel Hawthorne: 3.22%
- Oscar Wilde: 29.69%
- Robert Louis Stevenson: 41.05%
- Rudyard Kipling: 91.83%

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