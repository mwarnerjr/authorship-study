# Work-level (majority-vote) aggregated dev accuracy

Every model in this project is scored at excerpt level (isolated
300-token fragments). This report checks whether majority-voting
predictions across all excerpts from the same held-out dev work
reveals a materially different accuracy -- dev-only, see module
docstring for why this is never computed against test_work.

| Model | Excerpt-level dev accuracy | Work-level dev accuracy | N works |
|---|---:|---:|---:|
| Logistic regression (function words) | 41.42% | 66.67% | 15 |
| Neural Transformer | 41.77% | 60.00% | 15 |

## Logistic regression (function words) -- per-work detail

| Author | Book ID | N excerpts | Majority prediction | Correct |
|---|---:|---:|---|---|
| Arthur Conan Doyle | 2852 | 227 | Arthur Conan Doyle | yes |
| Bram Stoker | 1188 | 222 | Bram Stoker | yes |
| Charles Dickens | 98 | 547 | Charles Dickens | yes |
| Charlotte Brontë | 30486 | 922 | Jane Austen | no |
| H.G. Wells | 159 | 172 | H.G. Wells | yes |
| H.P. Lovecraft | 31469 | 41 | H.P. Lovecraft | yes |
| Herman Melville | 1900 | 435 | Nathaniel Hawthorne | no |
| Jane Austen | 121 | 301 | Jane Austen | yes |
| Lewis Carroll | 12 | 123 | Lewis Carroll | yes |
| Mark Twain | 86 | 472 | Mark Twain | yes |
| Mary Shelley | 15238 | 181 | Bram Stoker | no |
| Nathaniel Hawthorne | 2081 | 311 | Herman Melville | no |
| Oscar Wilde | 902 | 64 | Rudyard Kipling | no |
| Robert Louis Stevenson | 421 | 324 | Robert Louis Stevenson | yes |
| Rudyard Kipling | 1937 | 257 | Rudyard Kipling | yes |

## Neural Transformer -- per-work detail

| Author | Book ID | N excerpts | Majority prediction | Correct |
|---|---:|---:|---|---|
| Arthur Conan Doyle | 2852 | 227 | Arthur Conan Doyle | yes |
| Bram Stoker | 1188 | 222 | Herman Melville | no |
| Charles Dickens | 98 | 547 | Charles Dickens | yes |
| Charlotte Brontë | 30486 | 922 | Jane Austen | no |
| H.G. Wells | 159 | 172 | H.G. Wells | yes |
| H.P. Lovecraft | 31469 | 41 | H.P. Lovecraft | yes |
| Herman Melville | 1900 | 435 | Nathaniel Hawthorne | no |
| Jane Austen | 121 | 301 | Jane Austen | yes |
| Lewis Carroll | 12 | 123 | Lewis Carroll | yes |
| Mark Twain | 86 | 472 | Mark Twain | yes |
| Mary Shelley | 15238 | 181 | Charlotte Brontë | no |
| Nathaniel Hawthorne | 2081 | 311 | Herman Melville | no |
| Oscar Wilde | 902 | 64 | Charles Dickens | no |
| Robert Louis Stevenson | 421 | 324 | Robert Louis Stevenson | yes |
| Rudyard Kipling | 1937 | 257 | Rudyard Kipling | yes |