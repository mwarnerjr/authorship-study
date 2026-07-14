# Training Monitoring Report

Per-epoch numbers below are **dev accuracy** -- a held-out work evaluated repeatedly during training/development, used to track progress and diagnose problems. It is NOT a blind test set (see docs/project-journal.md section 9). The only unbiased numbers in this report are under "Final test evaluation", each produced by `authorship-final-eval` exactly once against a frozen snapshot.

## Runs found

| Run | Snapshots | Epoch range |
|---|---:|---|
| cv_fold0 | 13 | 1-20 |
| cv_fold1 | 11 | 1-20 |
| cv_fold2 | 11 | 1-20 |
| full_run | 12 | 1-20 |
| full_run_v2 | 9 | 1-20 |
| full_run_v3 | 12 | 1-20 |
| full_run_v4 | 12 | 1-20 |
| full_run_v5_capped | 11 | 1-20 |

## Final test evaluation (one-time, blind)

| Eval | Test accuracy |
|---|---:|
| baseline_v1 | 53.20% |
| delta_char_v1 | 33.52% |
| delta_fw_v1 | 28.90% |
| full_run_v4 | 44.83% |

## Run: cv_fold0

| Epoch | Val acc | Dev acc |
|---:|---:|---:|
| 1 | 63.77% | 30.81% |
| 2 | 76.92% | 38.46% |
| 3 | 77.58% | 35.15% |
| 4 | 87.61% | 47.08% |
| 5 | 87.70% | 47.04% |
| 6 | 88.08% | 46.79% |
| 7 | 91.67% | 49.11% |
| 10 | 92.81% | 46.31% |
| 13 | 93.09% | 45.78% |
| 14 | 93.47% | 47.51% |
| 15 | 94.23% | 48.85% |
| 17 | 95.36% | 50.73% |
| 20 | 94.99% | 50.71% |

No overfitting divergence detected (either too little dev-evaluated history, or the val-dev gap didn't meaningfully widen after dev accuracy peaked).

### Per-author dev accuracy vs. training word count

| Author | Train words | Dev acc |
|---|---:|---:|
| Herman Melville | 306,482 | 11.72% |
| Oscar Wilde | 137,445 | 23.44% |
| Bram Stoker | 323,855 | 23.62% |
| Mary Shelley | 174,621 | 26.52% |
| Mark Twain | 255,575 | 34.95% |
| Jane Austen | 279,469 | 37.21% |
| Robert Louis Stevenson | 126,694 | 38.61% |
| Charles Dickens | 892,751 | 53.75% |
| H.G. Wells | 108,574 | 56.03% |
| Charlotte Brontë | 377,941 | 73.43% |
| Nathaniel Hawthorne | 230,135 | 74.16% |
| Rudyard Kipling | 155,403 | 75.86% |
| Arthur Conan Doyle | 243,087 | 87.30% |
| H.P. Lovecraft | 118,960 | 90.24% |
| Lewis Carroll | 91,397 | 95.37% |

## Run: cv_fold1

| Epoch | Val acc | Dev acc |
|---:|---:|---:|
| 1 | 63.50% | 46.33% |
| 2 | 76.03% | 49.61% |
| 3 | 86.50% | 55.83% |
| 4 | 89.63% | 52.10% |
| 5 | 91.29% | 55.12% |
| 6 | 91.49% | 54.99% |
| 7 | 91.88% | 57.20% |
| 10 | 92.47% | 56.84% |
| 11 | 93.74% | 56.13% |
| 15 | 90.70% | 48.85% |
| 20 | 92.66% | 54.52% |

**Retraining trigger flagged**: dev accuracy peaked at epoch 7 (57.20%), where the val-dev gap was 34.68%. By epoch 20 (dev 54.52%) that gap had widened to 38.14% (+3.46%). This is the signature of overfitting to training-work content rather than learning transferable author style -- consider early stopping around epoch 7, or more regularization.

### Per-author dev accuracy vs. training word count

| Author | Train words | Dev acc |
|---|---:|---:|
| Herman Melville | 306,482 | 0.70% |
| Nathaniel Hawthorne | 230,135 | 6.75% |
| Bram Stoker | 323,855 | 16.22% |
| Mary Shelley | 174,621 | 34.81% |
| H.G. Wells | 108,574 | 37.21% |
| Jane Austen | 279,469 | 38.62% |
| Oscar Wilde | 137,445 | 56.44% |
| Charlotte Brontë | 377,941 | 62.72% |
| Mark Twain | 255,575 | 70.97% |
| Charles Dickens | 892,751 | 76.60% |
| Rudyard Kipling | 155,403 | 80.93% |
| Robert Louis Stevenson | 126,694 | 87.04% |
| Arthur Conan Doyle | 243,087 | 90.17% |
| H.P. Lovecraft | 118,960 | 94.29% |
| Lewis Carroll | 91,397 | 95.93% |

## Run: cv_fold2

| Epoch | Val acc | Dev acc |
|---:|---:|---:|
| 1 | 58.88% | 12.48% |
| 2 | 79.34% | 24.15% |
| 3 | 85.93% | 27.46% |
| 5 | 89.12% | 29.10% |
| 6 | 91.42% | 30.30% |
| 10 | 90.72% | 32.31% |
| 11 | 92.51% | 35.08% |
| 15 | 90.12% | 37.58% |
| 17 | 92.81% | 30.13% |
| 18 | 93.81% | 31.68% |
| 20 | 89.62% | 32.78% |

**Retraining trigger flagged**: dev accuracy peaked at epoch 15 (37.58%), where the val-dev gap was 52.54%. By epoch 20 (dev 32.78%) that gap had widened to 56.84% (+4.30%). This is the signature of overfitting to training-work content rather than learning transferable author style -- consider early stopping around epoch 15, or more regularization.

### Per-author dev accuracy vs. training word count

| Author | Train words | Dev acc |
|---|---:|---:|
| Charlotte Brontë | 377,941 | 0.43% |
| Herman Melville | 306,482 | 0.73% |
| Jane Austen | 279,469 | 1.22% |
| Rudyard Kipling | 155,403 | 14.29% |
| Mary Shelley | 174,621 | 14.92% |
| Bram Stoker | 323,855 | 16.79% |
| Oscar Wilde | 137,445 | 17.19% |
| Nathaniel Hawthorne | 230,135 | 25.35% |
| Mark Twain | 255,575 | 27.81% |
| H.G. Wells | 108,574 | 39.80% |
| Robert Louis Stevenson | 126,694 | 54.94% |
| H.P. Lovecraft | 118,960 | 66.67% |
| Charles Dickens | 892,751 | 69.24% |
| Arthur Conan Doyle | 243,087 | 90.53% |
| Lewis Carroll | 91,397 | 97.56% |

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

## Run: full_run_v5_capped

| Epoch | Val acc | Dev acc |
|---:|---:|---:|
| 1 | 64.70% | 25.27% |
| 2 | 77.81% | 32.85% |
| 3 | 86.42% | 38.40% |
| 5 | 87.92% | 40.66% |
| 7 | 91.01% | 36.44% |
| 9 | 92.88% | 41.94% |
| 10 | 92.79% | 36.75% |
| 14 | 92.98% | 37.64% |
| 15 | 91.85% | 34.12% |
| 17 | 94.29% | 38.94% |
| 20 | 94.66% | 42.99% |

No overfitting divergence detected (either too little dev-evaluated history, or the val-dev gap didn't meaningfully widen after dev accuracy peaked).

### Per-author dev accuracy vs. training word count

| Author | Train words | Dev acc |
|---|---:|---:|
| Charlotte Brontë | 377,941 | 1.19% |
| Nathaniel Hawthorne | 230,135 | 6.75% |
| Herman Melville | 306,482 | 11.95% |
| Bram Stoker | 323,855 | 14.41% |
| Oscar Wilde | 137,445 | 23.44% |
| Mary Shelley | 174,621 | 27.07% |
| H.G. Wells | 108,574 | 41.28% |
| H.P. Lovecraft | 118,960 | 63.41% |
| Charles Dickens | 892,751 | 65.27% |
| Mark Twain | 255,575 | 69.70% |
| Jane Austen | 279,469 | 71.10% |
| Rudyard Kipling | 155,403 | 76.26% |
| Robert Louis Stevenson | 126,694 | 86.42% |
| Arthur Conan Doyle | 243,087 | 90.75% |
| Lewis Carroll | 91,397 | 95.93% |
