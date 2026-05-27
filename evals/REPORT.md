# Job Matcher Eval Report

k = 10, threshold = 2 keyword matches per hit, n = 25 cases

## Overall

| method | hit_rate | recall@k | mrr |
|---|---|---|---|
| faiss | 0.348 | 0.84 | 0.608 |
| tfidf | 0.5 | 0.92 | 0.609 |

## By domain

| domain | n | faiss hit_rate | faiss recall@k | faiss mrr | tfidf hit_rate | tfidf recall@k | tfidf mrr |
|---|---|---|---|---|---|---|---|
| backend-go | 3 | 0.333 | 1 | 0.381 | 0.3 | 1 | 0.187 |
| data-engineer | 3 | 0.067 | 0.667 | 0.139 | 0.4 | 1 | 0.778 |
| devops | 3 | 0.333 | 1 | 0.464 | 0.633 | 1 | 0.667 |
| frontend-react | 3 | 0.833 | 1 | 1.0 | 0.733 | 1 | 0.778 |
| fullstack | 3 | 0.467 | 1 | 1.0 | 0.8 | 1 | 0.833 |
| ml-python | 4 | 0.2 | 0.75 | 0.562 | 0.45 | 1 | 0.5 |
| mobile-ios | 3 | 0.367 | 1 | 1.0 | 0.5 | 1 | 0.833 |
| security | 3 | 0.233 | 0.333 | 0.333 | 0.2 | 0.333 | 0.333 |
