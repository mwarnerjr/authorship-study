# Training Monitoring Report

## Runs found

| Run | Snapshots | Epoch range |
|---|---:|---|
| full_run | 12 | 1-20 |
| full_run_v2 | 9 | 1-20 |
| full_run_v3 | 12 | 1-20 |

## Run: full_run

| Epoch | Val acc | Test acc |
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

**Retraining trigger flagged**: test accuracy peaked at epoch 8 (44.66%), where the val-test gap was 48.34%. By epoch 20 (test 41.62%) that gap had widened to 53.14% (+4.80%). This is the signature of overfitting to training-work content rather than learning transferable author style -- consider early stopping around epoch 8, or more regularization.

### Per-author test accuracy vs. training word count

| Author | Train words | Test acc |
|---|---:|---:|
| Edgar Allan Poe | — | 0.00% |
| Charlotte Brontë | 465,990 | 3.04% |
| Herman Melville | 320,840 | 11.26% |
| Nathaniel Hawthorne | 335,010 | 12.22% |
| Bram Stoker | 413,364 | 16.22% |
| Oscar Wilde | 155,198 | 26.56% |
| Mary Shelley | 249,663 | 39.23% |
| H.G. Wells | 141,028 | 39.53% |
| Mark Twain | 326,375 | 60.38% |
| Charles Dickens | 1,050,720 | 68.37% |
| Jane Austen | 398,328 | 69.77% |
| H.P. Lovecraft | 86,088 | 75.61% |
| Robert Louis Stevenson | 195,331 | 87.65% |
| Arthur Conan Doyle | 286,514 | 88.55% |
| Lewis Carroll | 96,574 | 96.75% |

## Run: full_run_v2

| Epoch | Val acc | Test acc |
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

No overfitting divergence detected (either too little test-evaluated history, or the val-test gap didn't meaningfully widen after test accuracy peaked).

### Per-author test accuracy vs. training word count

| Author | Train words | Test acc |
|---|---:|---:|
| Edgar Allan Poe | — | 0.00% |
| Charlotte Brontë | 465,990 | 2.39% |
| Oscar Wilde | 155,198 | 4.69% |
| Herman Melville | 320,840 | 6.90% |
| Nathaniel Hawthorne | 335,010 | 7.40% |
| Mary Shelley | 249,663 | 8.29% |
| Bram Stoker | 413,364 | 49.10% |
| Jane Austen | 398,328 | 49.50% |
| H.G. Wells | 141,028 | 51.16% |
| H.P. Lovecraft | 86,088 | 65.85% |
| Mark Twain | 326,375 | 71.40% |
| Charles Dickens | 1,050,720 | 75.14% |
| Robert Louis Stevenson | 195,331 | 85.19% |
| Arthur Conan Doyle | 286,514 | 91.63% |
| Lewis Carroll | 96,574 | 97.56% |

## Run: full_run_v3

| Epoch | Val acc | Test acc |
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

No overfitting divergence detected (either too little test-evaluated history, or the val-test gap didn't meaningfully widen after test accuracy peaked).

### Per-author test accuracy vs. training word count

| Author | Train words | Test acc |
|---|---:|---:|
| Charlotte Brontë | 465,990 | 3.47% |
| Herman Melville | 320,840 | 6.44% |
| Oscar Wilde | 155,198 | 15.62% |
| Nathaniel Hawthorne | 335,010 | 16.40% |
| Mary Shelley | 249,663 | 37.02% |
| Jane Austen | 398,328 | 39.87% |
| Bram Stoker | 413,364 | 40.99% |
| H.G. Wells | 141,028 | 59.30% |
| Charles Dickens | 1,050,720 | 66.73% |
| Rudyard Kipling | 213,858 | 71.21% |
| H.P. Lovecraft | 86,088 | 73.17% |
| Robert Louis Stevenson | 195,331 | 79.63% |
| Mark Twain | 326,375 | 87.92% |
| Arthur Conan Doyle | 286,514 | 95.59% |
| Lewis Carroll | 96,574 | 95.93% |
