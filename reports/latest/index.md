# Training Monitoring Report

Per-epoch numbers below are **dev accuracy** -- a held-out work evaluated repeatedly during training/development, used to track progress and diagnose problems. It is NOT a blind test set (see docs/project-journal.md section 9). The only unbiased numbers in this report are under "Final test evaluation", each produced by `authorship-final-eval` exactly once against a frozen snapshot.

## Runs found

| Run | Snapshots | Epoch range |
|---|---:|---|
| full_run | 12 | 1-20 |
| full_run_v2 | 9 | 1-20 |
| full_run_v3 | 12 | 1-20 |
| full_run_v4 | 12 | 1-20 |

## Final test evaluation (one-time, blind)

| Eval | Test accuracy |
|---|---:|
| full_run_v4 | 44.83% |

## Run: full_run

| Epoch | Val acc | Dev acc |
|---:|---:|---:|
| 1 | 74.63% | 31.07% |
| 2 | 82.02% | 35.49% |
| 3 | 88.69% | 35.51% |
| 4 | 90.18% | 39.88% |
| 5 | 88.64% | 34.18% |
| 6 | 90.40% | 39.28% |
| 7 | 92.39% | 42.68% |
| 8 | 93.00% | 44.66% |
| 10 | 92.66% | 42.66% |
| 12 | 93.99% | 41.25% |
| 15 | 93.99% | 39.74% |
| 20 | 94.76% | 41.62% |

**Retraining trigger flagged**: dev accuracy peaked at epoch 8 (44.66%), where the val-dev gap was 48.34%. By epoch 20 (dev 41.62%) that gap had widened to 53.14% (+4.80%). This is the signature of overfitting to training-work content rather than learning transferable author style -- consider early stopping around epoch 8, or more regularization.

### Per-author dev accuracy vs. training word count

| Author | Train words | Dev acc |
|---|---:|---:|
| Edgar Allan Poe | — | 0.00% |
| Charlotte Brontë | 377,941 | 3.04% |
| Herman Melville | 306,482 | 11.26% |
| Nathaniel Hawthorne | 230,135 | 12.22% |
| Bram Stoker | 323,855 | 16.22% |
| Oscar Wilde | 137,445 | 26.56% |
| Mary Shelley | 174,621 | 39.23% |
| H.G. Wells | 108,574 | 39.53% |
| Mark Twain | 255,575 | 60.38% |
| Charles Dickens | 892,751 | 68.37% |
| Jane Austen | 279,469 | 69.77% |
| H.P. Lovecraft | 118,960 | 75.61% |
| Robert Louis Stevenson | 126,694 | 87.65% |
| Arthur Conan Doyle | 243,087 | 88.55% |
| Lewis Carroll | 91,397 | 96.75% |

## Run: full_run_v2

| Epoch | Val acc | Dev acc |
|---:|---:|---:|
| 1 | 73.75% | 29.03% |
| 2 | 87.93% | 37.37% |
| 3 | 89.29% | 40.40% |
| 4 | 92.66% | 36.20% |
| 5 | 93.53% | 41.28% |
| 10 | 93.10% | 41.78% |
| 11 | 93.86% | 39.67% |
| 15 | 95.98% | 40.57% |
| 20 | 93.59% | 41.78% |

No overfitting divergence detected (either too little dev-evaluated history, or the val-dev gap didn't meaningfully widen after dev accuracy peaked).

### Per-author dev accuracy vs. training word count

| Author | Train words | Dev acc |
|---|---:|---:|
| Edgar Allan Poe | — | 0.00% |
| Charlotte Brontë | 377,941 | 2.39% |
| Oscar Wilde | 137,445 | 4.69% |
| Herman Melville | 306,482 | 6.90% |
| Nathaniel Hawthorne | 230,135 | 7.40% |
| Mary Shelley | 174,621 | 8.29% |
| Bram Stoker | 323,855 | 49.10% |
| Jane Austen | 279,469 | 49.50% |
| H.G. Wells | 108,574 | 51.16% |
| H.P. Lovecraft | 118,960 | 65.85% |
| Mark Twain | 255,575 | 71.40% |
| Charles Dickens | 892,751 | 75.14% |
| Robert Louis Stevenson | 126,694 | 85.19% |
| Arthur Conan Doyle | 243,087 | 91.63% |
| Lewis Carroll | 91,397 | 97.56% |

## Run: full_run_v3

| Epoch | Val acc | Dev acc |
|---:|---:|---:|
| 1 | 75.79% | 27.75% |
| 2 | 87.92% | 40.83% |
| 3 | 89.87% | 41.27% |
| 4 | 90.98% | 42.94% |
| 5 | 92.09% | 41.73% |
| 6 | 93.67% | 45.10% |
| 7 | 94.15% | 38.75% |
| 9 | 94.20% | 43.64% |
| 10 | 93.25% | 42.31% |
| 15 | 90.77% | 37.96% |
| 16 | 94.30% | 41.62% |
| 20 | 94.25% | 45.38% |

No overfitting divergence detected (either too little dev-evaluated history, or the val-dev gap didn't meaningfully widen after dev accuracy peaked).

### Per-author dev accuracy vs. training word count

| Author | Train words | Dev acc |
|---|---:|---:|
| Charlotte Brontë | 377,941 | 3.47% |
| Herman Melville | 306,482 | 6.44% |
| Oscar Wilde | 137,445 | 15.62% |
| Nathaniel Hawthorne | 230,135 | 16.40% |
| Mary Shelley | 174,621 | 37.02% |
| Jane Austen | 279,469 | 39.87% |
| Bram Stoker | 323,855 | 40.99% |
| H.G. Wells | 108,574 | 59.30% |
| Charles Dickens | 892,751 | 66.73% |
| Rudyard Kipling | 155,403 | 71.21% |
| H.P. Lovecraft | 118,960 | 73.17% |
| Robert Louis Stevenson | 126,694 | 79.63% |
| Mark Twain | 255,575 | 87.92% |
| Arthur Conan Doyle | 243,087 | 95.59% |
| Lewis Carroll | 91,397 | 95.93% |

## Run: full_run_v4

| Epoch | Val acc | Dev acc |
|---:|---:|---:|
| 1 | 74.54% | 27.85% |
| 2 | 86.81% | 33.72% |
| 3 | 91.06% | 39.31% |
| 4 | 92.56% | 34.09% |
| 5 | 93.02% | 40.07% |
| 6 | 93.86% | 40.90% |
| 9 | 94.06% | 41.01% |
| 10 | 93.99% | 37.73% |
| 11 | 94.39% | 36.46% |
| 15 | 93.02% | 36.31% |
| 19 | 95.30% | 39.79% |
| 20 | 94.91% | 41.77% |

No overfitting divergence detected (either too little dev-evaluated history, or the val-dev gap didn't meaningfully widen after dev accuracy peaked).

### Per-author dev accuracy vs. training word count

| Author | Train words | Dev acc |
|---|---:|---:|
| Charlotte Brontë | 377,941 | 2.82% |
| Oscar Wilde | 137,445 | 6.25% |
| Nathaniel Hawthorne | 230,135 | 16.40% |
| Mary Shelley | 174,621 | 22.65% |
| Herman Melville | 306,482 | 27.13% |
| Bram Stoker | 323,855 | 27.48% |
| Jane Austen | 279,469 | 33.22% |
| Mark Twain | 255,575 | 59.53% |
| Charles Dickens | 892,751 | 61.24% |
| Rudyard Kipling | 155,403 | 66.93% |
| H.G. Wells | 108,574 | 70.93% |
| H.P. Lovecraft | 118,960 | 78.05% |
| Robert Louis Stevenson | 126,694 | 78.40% |
| Arthur Conan Doyle | 243,087 | 90.31% |
| Lewis Carroll | 91,397 | 96.75% |
