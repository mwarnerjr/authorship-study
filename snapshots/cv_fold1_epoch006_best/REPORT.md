# Training snapshot: cv_fold1_epoch006_best

- Epoch: 6
- Train loss: 0.0916
- Val loss: 0.3129
- Val accuracy: 91.49%
- Held-out dev accuracy: 54.99%
  (repeatedly-inspected monitoring set, NOT a blind test set -- see `authorship-final-eval` for the one-time true test number)

## Per-author validation accuracy
- Arthur Conan Doyle: 94.81%
- Bram Stoker: 97.25%
- Charles Dickens: 86.09%
- Charlotte Brontë: 82.50%
- H.G. Wells: 93.62%
- H.P. Lovecraft: 95.56%
- Herman Melville: 86.15%
- Jane Austen: 93.42%
- Lewis Carroll: 91.18%
- Mark Twain: 85.53%
- Mary Shelley: 87.67%
- Nathaniel Hawthorne: 93.15%
- Oscar Wilde: 96.88%
- Robert Louis Stevenson: 97.83%
- Rudyard Kipling: 98.65%

## Per-author held-out dev accuracy
- Arthur Conan Doyle: 92.14%
- Bram Stoker: 22.52%
- Charles Dickens: 78.74%
- Charlotte Brontë: 56.87%
- H.G. Wells: 56.40%
- H.P. Lovecraft: 92.86%
- Herman Melville: 7.32%
- Jane Austen: 53.22%
- Lewis Carroll: 97.56%
- Mark Twain: 60.17%
- Mary Shelley: 4.42%
- Nathaniel Hawthorne: 7.07%
- Oscar Wilde: 30.67%
- Robert Louis Stevenson: 87.04%
- Rudyard Kipling: 82.10%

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