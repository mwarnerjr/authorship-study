# Failure-cluster diagnostics

Follow-up on the confusion-matrix critique (journal §19.5-19.6): is the
low-accuracy tail explainable by data volume, genuine Delta-space
stylistic overlap, or one-directional "sink" confusion rather than
mutual overlap?

## 1. Macro- vs. micro-average accuracy

Macro = unweighted mean of per-author accuracy. Micro = the usual
aggregate (correct / total), implicitly weighted by each author's
held-out excerpt count.

| Model | Split | Micro accuracy | Macro accuracy |
|---|---|---:|---:|
| Logistic regression (function words) | dev | 41.42% | 48.73% |
| Neural Transformer | dev | 41.77% | 49.21% |
| Logistic regression (function words) | test | 53.20% | 54.29% |
| Neural Transformer | test | 44.83% | 41.73% |
| Delta (function words) | test | 28.90% | 33.98% |
| Delta (character n-grams) | test | 33.52% | 37.56% |

## 2. Training volume vs. accuracy

### Logistic regression (dev)

Pearson r = -0.169 (n=15)

| Author | Training words | Accuracy |
|---|---:|---:|
| Lewis Carroll | 91,397 | 86.99% |
| H.G. Wells | 108,574 | 49.42% |
| H.P. Lovecraft | 118,960 | 78.05% |
| Robert Louis Stevenson | 126,694 | 69.14% |
| Oscar Wilde | 137,445 | 9.38% |
| Rudyard Kipling | 155,403 | 85.21% |
| Mary Shelley | 174,621 | 17.13% |
| Nathaniel Hawthorne | 230,135 | 15.76% |
| Arthur Conan Doyle | 243,087 | 84.58% |
| Mark Twain | 255,575 | 65.47% |
| Jane Austen | 279,469 | 60.47% |
| Herman Melville | 306,482 | 9.43% |
| Bram Stoker | 323,855 | 42.34% |
| Charlotte Brontë | 377,941 | 5.10% |
| Charles Dickens | 892,751 | 52.47% |

### Neural Transformer (dev)

Pearson r = -0.162 (n=15)

| Author | Training words | Accuracy |
|---|---:|---:|
| Lewis Carroll | 91,397 | 96.75% |
| H.G. Wells | 108,574 | 70.93% |
| H.P. Lovecraft | 118,960 | 78.05% |
| Robert Louis Stevenson | 126,694 | 78.40% |
| Oscar Wilde | 137,445 | 6.25% |
| Rudyard Kipling | 155,403 | 66.93% |
| Mary Shelley | 174,621 | 22.65% |
| Nathaniel Hawthorne | 230,135 | 16.40% |
| Arthur Conan Doyle | 243,087 | 90.31% |
| Mark Twain | 255,575 | 59.53% |
| Jane Austen | 279,469 | 33.22% |
| Herman Melville | 306,482 | 27.13% |
| Bram Stoker | 323,855 | 27.48% |
| Charlotte Brontë | 377,941 | 2.82% |
| Charles Dickens | 892,751 | 61.24% |

## 3. Burrows' Delta distance (function words) -- nearest neighbor per failure-cluster author

| Author | Nearest Delta neighbor | Distance | Matches top confusion-matrix target? |
|---|---|---:|---|
| Charlotte Brontë | Charles Dickens | 0.875 | no |
| Jane Austen | Charles Dickens | 1.138 | yes |
| Herman Melville | Nathaniel Hawthorne | 0.940 | yes |
| Nathaniel Hawthorne | Mary Shelley | 0.866 | no |
| Mary Shelley | Nathaniel Hawthorne | 0.866 | no |
| Bram Stoker | Charles Dickens | 0.832 | no |
| Oscar Wilde | Arthur Conan Doyle | 0.982 | no |

### Pairwise Delta distances among failure-cluster authors

| Author A | Author B | Distance |
|---|---|---:|
| Nathaniel Hawthorne | Mary Shelley | 0.866 |
| Herman Melville | Nathaniel Hawthorne | 0.940 |
| Charlotte Brontë | Bram Stoker | 0.957 |
| Charlotte Brontë | Herman Melville | 0.967 |
| Charlotte Brontë | Nathaniel Hawthorne | 1.022 |
| Charlotte Brontë | Mary Shelley | 1.024 |
| Charlotte Brontë | Oscar Wilde | 1.025 |
| Herman Melville | Oscar Wilde | 1.084 |
| Bram Stoker | Oscar Wilde | 1.084 |
| Nathaniel Hawthorne | Oscar Wilde | 1.103 |
| Herman Melville | Bram Stoker | 1.141 |
| Charlotte Brontë | Jane Austen | 1.149 |
| Nathaniel Hawthorne | Bram Stoker | 1.163 |
| Jane Austen | Bram Stoker | 1.216 |
| Mary Shelley | Oscar Wilde | 1.258 |
| Herman Melville | Mary Shelley | 1.270 |
| Mary Shelley | Bram Stoker | 1.298 |
| Jane Austen | Oscar Wilde | 1.317 |
| Jane Austen | Herman Melville | 1.355 |
| Jane Austen | Nathaniel Hawthorne | 1.414 |
| Jane Austen | Mary Shelley | 1.535 |

## 4. Confusion asymmetry -- mutual overlap vs. one-directional "sink"

Ratio near 0.5 = mutual/symmetric confusion. Ratio near 1.0 = one author
absorbs the other's misclassifications with little reverse traffic.

| Author A | Author B | A→B | B→A | Total | Asymmetry ratio |
|---|---|---:|---:|---:|---:|
| Charlotte Brontë | Jane Austen | 465 | 21 | 486 | 0.96 |
| Herman Melville | Nathaniel Hawthorne | 90 | 122 | 212 | 0.58 |
| Charlotte Brontë | Herman Melville | 139 | 7 | 146 | 0.95 |
| Charlotte Brontë | H.P. Lovecraft | 141 | 0 | 141 | 1.00 |
| Charles Dickens | Herman Melville | 31 | 50 | 81 | 0.62 |
| Jane Austen | Nathaniel Hawthorne | 17 | 58 | 75 | 0.77 |
| Herman Melville | Mary Shelley | 61 | 3 | 64 | 0.95 |
| Charles Dickens | Nathaniel Hawthorne | 36 | 27 | 63 | 0.57 |
| Bram Stoker | Mark Twain | 3 | 56 | 59 | 0.95 |
| Charles Dickens | Robert Louis Stevenson | 24 | 35 | 59 | 0.59 |
| Bram Stoker | Charlotte Brontë | 0 | 54 | 54 | 1.00 |
| Bram Stoker | Herman Melville | 29 | 25 | 54 | 0.54 |
| Arthur Conan Doyle | Herman Melville | 2 | 49 | 51 | 0.96 |
| Bram Stoker | H.P. Lovecraft | 49 | 2 | 51 | 0.96 |
| Bram Stoker | Mary Shelley | 0 | 49 | 49 | 1.00 |

## 4b. Confusion asymmetry -- Neural Transformer

| Author A | Author B | A→B | B→A | Total | Asymmetry ratio |
|---|---|---:|---:|---:|---:|
| Charlotte Brontë | Jane Austen | 501 | 55 | 556 | 0.90 |
| Charlotte Brontë | Herman Melville | 288 | 5 | 293 | 0.98 |
| Herman Melville | Nathaniel Hawthorne | 126 | 108 | 234 | 0.54 |
| Jane Austen | Nathaniel Hawthorne | 45 | 93 | 138 | 0.67 |
| Bram Stoker | Herman Melville | 63 | 8 | 71 | 0.89 |
| Charles Dickens | Herman Melville | 31 | 35 | 66 | 0.53 |
| Bram Stoker | Mark Twain | 4 | 58 | 62 | 0.94 |
| Charlotte Brontë | Mary Shelley | 4 | 53 | 57 | 0.93 |
| Herman Melville | Mary Shelley | 52 | 3 | 55 | 0.95 |
| Charles Dickens | Charlotte Brontë | 36 | 13 | 49 | 0.73 |
| Charles Dickens | H.G. Wells | 45 | 4 | 49 | 0.92 |
| Charles Dickens | Nathaniel Hawthorne | 38 | 11 | 49 | 0.78 |
| H.G. Wells | Herman Melville | 22 | 25 | 47 | 0.53 |
| Herman Melville | Robert Louis Stevenson | 20 | 24 | 44 | 0.55 |
| Charles Dickens | Jane Austen | 0 | 41 | 41 | 1.00 |
