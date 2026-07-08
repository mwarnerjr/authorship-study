# Training snapshot: full_run_v4_epoch010_periodic

- Epoch: 10
- Train loss: 0.0477
- Val loss: 0.2539
- Val accuracy: 93.99%
- Held-out dev accuracy: 37.73%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 85.42%
- Bram Stoker: 90.00%
- Charles Dickens: 97.88%
- Charlotte Brontë: 95.24%
- H.G. Wells: 92.50%
- H.P. Lovecraft: 97.73%
- Herman Melville: 93.88%
- Jane Austen: 96.49%
- Lewis Carroll: 100.00%
- Mark Twain: 95.88%
- Mary Shelley: 91.43%
- Nathaniel Hawthorne: 89.02%
- Oscar Wilde: 83.64%
- Robert Louis Stevenson: 83.72%
- Rudyard Kipling: 100.00%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 86.34%
- Bram Stoker: 34.68%
- Charles Dickens: 55.94%
- Charlotte Brontë: 4.56%
- H.G. Wells: 48.84%
- H.P. Lovecraft: 73.17%
- Herman Melville: 9.89%
- Jane Austen: 18.60%
- Lewis Carroll: 90.24%
- Mark Twain: 69.70%
- Mary Shelley: 6.63%
- Nathaniel Hawthorne: 3.22%
- Oscar Wilde: 1.56%
- Robert Louis Stevenson: 66.05%
- Rudyard Kipling: 87.16%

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