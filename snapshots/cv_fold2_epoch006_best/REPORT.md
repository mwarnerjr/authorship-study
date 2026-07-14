# Training snapshot: cv_fold2_epoch006_best

- Epoch: 6
- Train loss: 0.0799
- Val loss: 0.3058
- Val accuracy: 91.42%
- Held-out dev accuracy: 30.30%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 97.20%
- Bram Stoker: 91.67%
- Charles Dickens: 84.80%
- Charlotte Brontë: 92.11%
- H.G. Wells: 86.11%
- H.P. Lovecraft: 78.57%
- Herman Melville: 87.36%
- Jane Austen: 98.57%
- Lewis Carroll: 100.00%
- Mark Twain: 93.33%
- Mary Shelley: 92.31%
- Nathaniel Hawthorne: 95.24%
- Oscar Wilde: 90.20%
- Robert Louis Stevenson: 85.37%
- Rudyard Kipling: 97.50%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 89.94%
- Bram Stoker: 35.01%
- Charles Dickens: 44.51%
- Charlotte Brontë: 0.43%
- H.G. Wells: 29.59%
- H.P. Lovecraft: 66.67%
- Herman Melville: 0.98%
- Jane Austen: 14.20%
- Lewis Carroll: 95.93%
- Mark Twain: 54.94%
- Mary Shelley: 22.65%
- Nathaniel Hawthorne: 16.31%
- Oscar Wilde: 10.94%
- Robert Louis Stevenson: 50.89%
- Rudyard Kipling: 5.85%

## Hyperparameters
```json
{
  "data": {
    "authors_config": "cv_runs/fold2/authors.yaml",
    "chunk_size_tokens": 300,
    "max_excerpts_per_work": 400,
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
  "git_commit": "75678d932bfa9f7ac79481dbe516b50b7491779a",
  "platform": "Linux-5.15.0-185-generic-x86_64-with-glibc2.35",
  "python_version": "3.10.12",
  "torch_version": "2.3.1+rocm5.7"
}
```