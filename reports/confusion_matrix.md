# Excerpt-level confusion matrices (dev)

Rows = true author, columns = predicted author, counts of excerpts. Dev-only -- see analysis/work_level_eval.py module docstring for why.

## Logistic regression (function words) -- excerpt-level confusion matrix

Rows = true author, columns = predicted author. Diagonal (correct) in **bold**.

| True \ Pred | Doyle | Stoker | Dickens | Brontë | Wells | Lovecraft | Melville | Austen | Carroll | Twain | Shelley | Hawthorne | Wilde | Stevenson | Kipling |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Doyle | **192** | 5 | 5 |  | 6 | 1 | 2 |  |  |  |  | 7 | 3 | 2 | 4 |
| Stoker | 1 | **94** |  |  | 1 | 49 | 29 | 31 | 1 | 3 |  | 4 | 8 |  | 1 |
| Dickens | 23 | 31 | **287** | 15 | 7 | 3 | 31 | 7 | 9 | 15 | 14 | 36 | 20 | 24 | 25 |
| Brontë |  | 54 | 21 | **47** |  | 141 | 139 | 465 |  | 25 | 8 | 13 | 6 | 1 | 2 |
| Wells | 11 | 10 | 8 | 4 | **85** | 1 | 3 | 1 |  | 9 | 7 | 3 | 2 | 11 | 17 |
| Lovecraft |  | 2 | 1 |  |  | **32** |  |  |  | 3 | 3 |  |  |  |  |
| Melville | 49 | 25 | 50 | 7 | 8 | 28 | **41** |  | 3 | 20 | 61 | 90 | 22 | 14 | 17 |
| Austen | 6 | 12 | 22 | 21 |  |  | 2 | **182** | 1 | 1 | 19 | 17 | 5 | 13 |  |
| Carroll | 1 | 4 | 1 |  |  |  | 1 |  | **107** | 2 |  |  | 1 | 1 | 5 |
| Twain | 8 | 56 | 10 | 6 | 4 | 9 | 17 | 2 | 15 | **309** | 8 | 5 | 4 | 5 | 14 |
| Shelley | 2 | 49 | 3 | 32 | 2 | 21 | 3 |  |  | 5 | **31** | 2 | 16 | 6 | 9 |
| Hawthorne | 4 | 12 | 27 | 1 |  | 13 | 122 | 58 | 8 | 1 | 6 | **49** | 5 | 5 |  |
| Wilde | 3 | 6 | 5 |  | 3 |  |  |  | 3 |  |  | 3 | **6** | 4 | 31 |
| Stevenson | 9 | 14 | 35 | 6 | 5 |  | 6 | 2 | 4 | 7 | 2 |  |  | **224** | 10 |
| Kipling | 3 | 9 |  | 1 | 2 | 4 | 4 |  | 4 | 6 |  | 1 | 3 | 1 | **219** |

## Neural Transformer -- excerpt-level confusion matrix

Rows = true author, columns = predicted author. Diagonal (correct) in **bold**.

| True \ Pred | Doyle | Stoker | Dickens | Brontë | Wells | Lovecraft | Melville | Austen | Carroll | Twain | Shelley | Hawthorne | Wilde | Stevenson | Kipling |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Doyle | **205** | 2 | 2 |  | 8 | 1 |  |  |  |  |  | 6 | 2 | 1 |  |
| Stoker | 6 | **61** |  |  | 2 | 35 | 63 | 34 | 2 | 4 | 4 | 8 | 3 |  |  |
| Dickens | 18 | 15 | **335** | 36 | 45 | 1 | 31 |  | 3 | 2 | 1 | 38 | 5 | 17 |  |
| Brontë |  | 29 | 13 | **26** | 2 | 26 | 288 | 501 | 5 | 9 | 4 | 15 | 2 | 2 |  |
| Wells | 1 | 6 | 4 | 6 | **122** | 3 | 22 |  |  |  | 1 | 3 | 2 | 2 |  |
| Lovecraft |  | 2 |  |  | 4 | **32** | 1 |  |  | 1 | 1 |  |  |  |  |
| Melville | 25 | 8 | 35 | 5 | 25 | 9 | **118** |  |  | 2 | 52 | 126 | 10 | 20 |  |
| Austen | 2 | 4 | 41 | 55 | 2 |  | 9 | **100** |  |  | 4 | 45 | 2 | 37 |  |
| Carroll |  |  |  | 4 |  |  |  |  | **119** |  |  |  |  |  |  |
| Twain | 3 | 58 | 11 | 10 | 12 | 15 | 30 | 1 | 32 | **281** | 2 | 12 | 2 | 2 | 1 |
| Shelley | 2 | 22 | 12 | 53 | 1 | 2 | 3 |  | 2 |  | **41** | 26 | 8 | 9 |  |
| Hawthorne | 3 | 8 | 11 | 1 | 3 | 11 | 108 | 93 | 12 | 5 | 3 | **51** |  | 2 |  |
| Wilde | 2 | 8 | 17 | 6 | 14 |  | 3 |  |  | 1 | 1 | 8 | **4** |  |  |
| Stevenson |  | 6 | 20 | 6 | 6 |  | 24 |  |  | 5 | 2 |  | 1 | **254** |  |
| Kipling | 3 | 24 | 6 | 1 | 18 | 9 | 15 |  |  |  |  | 4 | 5 |  | **172** |