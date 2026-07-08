# Training snapshot: full_run_v4_epoch001_best

- Epoch: 1
- Train loss: 1.3977
- Val loss: 0.7879
- Val accuracy: 74.54%
- Held-out dev accuracy: 27.85%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 61.46%
- Bram Stoker: 75.45%
- Charles Dickens: 79.05%
- Charlotte Brontë: 78.91%
- H.G. Wells: 20.00%
- H.P. Lovecraft: 68.18%
- Herman Melville: 95.92%
- Jane Austen: 90.35%
- Lewis Carroll: 43.59%
- Mark Twain: 92.78%
- Mary Shelley: 60.00%
- Nathaniel Hawthorne: 67.07%
- Oscar Wilde: 52.73%
- Robert Louis Stevenson: 20.93%
- Rudyard Kipling: 87.32%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 53.30%
- Bram Stoker: 22.07%
- Charles Dickens: 36.38%
- Charlotte Brontë: 0.00%
- H.G. Wells: 7.56%
- H.P. Lovecraft: 43.90%
- Herman Melville: 44.60%
- Jane Austen: 16.94%
- Lewis Carroll: 36.59%
- Mark Twain: 73.31%
- Mary Shelley: 4.42%
- Nathaniel Hawthorne: 0.32%
- Oscar Wilde: 4.69%
- Robert Louis Stevenson: 22.53%
- Rudyard Kipling: 62.26%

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