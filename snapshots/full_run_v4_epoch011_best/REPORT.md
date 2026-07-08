# Training snapshot: full_run_v4_epoch011_best

- Epoch: 11
- Train loss: 0.0433
- Val loss: 0.2162
- Val accuracy: 94.39%
- Held-out dev accuracy: 36.46%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 83.33%
- Bram Stoker: 92.73%
- Charles Dickens: 98.67%
- Charlotte Brontë: 93.88%
- H.G. Wells: 85.00%
- H.P. Lovecraft: 100.00%
- Herman Melville: 95.92%
- Jane Austen: 98.25%
- Lewis Carroll: 94.87%
- Mark Twain: 90.72%
- Mary Shelley: 88.57%
- Nathaniel Hawthorne: 93.90%
- Oscar Wilde: 94.55%
- Robert Louis Stevenson: 93.02%
- Rudyard Kipling: 94.37%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 84.14%
- Bram Stoker: 22.97%
- Charles Dickens: 63.99%
- Charlotte Brontë: 0.87%
- H.G. Wells: 22.67%
- H.P. Lovecraft: 95.12%
- Herman Melville: 9.66%
- Jane Austen: 45.51%
- Lewis Carroll: 90.24%
- Mark Twain: 50.00%
- Mary Shelley: 11.05%
- Nathaniel Hawthorne: 5.47%
- Oscar Wilde: 7.81%
- Robert Louis Stevenson: 72.53%
- Rudyard Kipling: 76.26%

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