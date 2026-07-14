# Shortcut-learning diagnostic

Checks whether per-author accuracy tracks *distinctive vocabulary*
(proper nouns, invented words, recurring names) shared between an
author's training works and their held-out work, rather than
transferable style. A high overlap fraction with a high accuracy is
consistent with a lexical shortcut; a high accuracy with LOW overlap
(e.g. an author whose held-out work shares no character names with
training) is evidence of a real stylistic signal instead.

## Vocabulary overlap: train-distinctive tokens reappearing in held-out work

| Author | # distinctive tokens | Dev overlap | Test overlap |
|---|---:|---:|---:|
| Mark Twain | 50 | 10% | 34% |
| Charlotte Brontë | 50 | 24% | 28% |
| Oscar Wilde | 50 | 4% | 16% |
| Mary Shelley | 50 | 20% | 10% |
| H.P. Lovecraft | 50 | 8% | 8% |
| Arthur Conan Doyle | 50 | 8% | 6% |
| Jane Austen | 50 | 4% | 4% |
| Charles Dickens | 50 | 0% | 4% |
| Rudyard Kipling | 50 | 32% | 4% |
| Nathaniel Hawthorne | 50 | 4% | 4% |
| Bram Stoker | 50 | 2% | 4% |
| H.G. Wells | 50 | 2% | 2% |
| Herman Melville | 50 | 22% | 0% |
| Lewis Carroll | 50 | 12% | 0% |
| Robert Louis Stevenson | 50 | 48% | 0% |

Pearson correlation, test-vocabulary-overlap vs. per-author test accuracy: r = 0.022 (n=15).

## Model-informed check (dev set only): does having a shortcut token in
the excerpt predict correctness, within the same author?

| Author | N with token | Acc with token | N without token | Acc without token |
|---|---:|---:|---:|---:|
| Arthur Conan Doyle | 110 | 100% | 117 | 81% |
| Bram Stoker | 3 | 0% | 219 | 28% |
| Charles Dickens | 0 | n/a | 547 | 61% |
| Charlotte Brontë | 25 | 4% | 897 | 3% |
| H.G. Wells | 5 | 100% | 167 | 70% |
| H.P. Lovecraft | 4 | 100% | 37 | 76% |
| Herman Melville | 28 | 79% | 407 | 24% |
| Jane Austen | 93 | 37% | 208 | 32% |
| Lewis Carroll | 119 | 100% | 4 | 0% |
| Mark Twain | 7 | 86% | 465 | 59% |
| Mary Shelley | 19 | 32% | 162 | 22% |
| Nathaniel Hawthorne | 2 | 100% | 309 | 16% |
| Oscar Wilde | 3 | 33% | 61 | 5% |
| Robert Louis Stevenson | 185 | 88% | 139 | 66% |
| Rudyard Kipling | 173 | 94% | 84 | 11% |