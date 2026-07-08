# Training snapshot: full_run_v4_epoch019_best

- Epoch: 19
- Train loss: 0.0204
- Val loss: 0.2002
- Val accuracy: 95.30%
- Held-out dev accuracy: 39.79%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 86.46%
- Bram Stoker: 95.45%
- Charles Dickens: 97.35%
- Charlotte Brontë: 93.88%
- H.G. Wells: 95.00%
- H.P. Lovecraft: 97.73%
- Herman Melville: 94.56%
- Jane Austen: 97.37%
- Lewis Carroll: 100.00%
- Mark Twain: 96.91%
- Mary Shelley: 91.43%
- Nathaniel Hawthorne: 91.46%
- Oscar Wilde: 96.36%
- Robert Louis Stevenson: 95.35%
- Rudyard Kipling: 98.59%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 87.67%
- Bram Stoker: 21.17%
- Charles Dickens: 61.24%
- Charlotte Brontë: 4.99%
- H.G. Wells: 56.40%
- H.P. Lovecraft: 85.37%
- Herman Melville: 13.56%
- Jane Austen: 9.63%
- Lewis Carroll: 96.75%
- Mark Twain: 65.89%
- Mary Shelley: 18.78%
- Nathaniel Hawthorne: 7.40%
- Oscar Wilde: 14.06%
- Robert Louis Stevenson: 82.10%
- Rudyard Kipling: 85.99%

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