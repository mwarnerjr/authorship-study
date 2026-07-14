# Training snapshot: cv_fold1_epoch007_best

- Epoch: 7
- Train loss: 0.0686
- Val loss: 0.3198
- Val accuracy: 91.88%
- Held-out dev accuracy: 57.20%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 97.40%
- Bram Stoker: 86.24%
- Charles Dickens: 92.17%
- Charlotte Brontë: 82.50%
- H.G. Wells: 95.74%
- H.P. Lovecraft: 95.56%
- Herman Melville: 98.46%
- Jane Austen: 93.42%
- Lewis Carroll: 79.41%
- Mark Twain: 86.84%
- Mary Shelley: 94.52%
- Nathaniel Hawthorne: 90.41%
- Oscar Wilde: 90.62%
- Robert Louis Stevenson: 95.65%
- Rudyard Kipling: 100.00%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 94.59%
- Bram Stoker: 2.70%
- Charles Dickens: 81.16%
- Charlotte Brontë: 68.32%
- H.G. Wells: 61.05%
- H.P. Lovecraft: 98.57%
- Herman Melville: 20.44%
- Jane Austen: 34.85%
- Lewis Carroll: 91.06%
- Mark Twain: 70.76%
- Mary Shelley: 7.18%
- Nathaniel Hawthorne: 0.64%
- Oscar Wilde: 36.00%
- Robert Louis Stevenson: 86.42%
- Rudyard Kipling: 84.82%

## Hyperparameters
```json
{
  "data": {
    "authors_config": "cv_runs/fold1/authors.yaml",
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