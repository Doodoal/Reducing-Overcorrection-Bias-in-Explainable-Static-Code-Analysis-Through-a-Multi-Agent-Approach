# Data

Our project uses a dataset built by combining three benchmarks (HumanEval, MBPP, Quixbugs).

For our different experiments, this combined dataset is split into two datasets:

- `dev` (35% split): A smaller subset used for quick iterations between prompts combinations. Used to select the final flow candidate that will be tested in our study.
- `test` (65% split): A larger subset, for increased statistical power and a more thorough data analysis. Used to test our final flow candidate.

Each row of the dataset is a coding task with two solutions: a correct one, and a buggy one. That means that one task row contains in reality two classification tests.

| | Full | Dev | Test |
|---|---:|---:|---:|
| Number of tasks `(N_task)` | 734| 257 | 477 | 
| Number of tests `(N = N_task * 2)` | 1468 | 514| 954 |


See [Summary Statistics](#summary-statistics) for more detailed summaries.

## Files

| File | Contents |
|---|---|
| `raw/humaneval.jsonl`, `raw/mbpp.jsonl`, `raw/quixbugs.jsonl` | Source datasets|
| `config.py` | `DEV_PERCENTAGE` (0.35), `SEED` (42), `DATASETS` (sources to include) |
| `split.py` | Builds the combined dataset and the split |
| `processed/full_dataset.jsonl` | All sources combined, exact duplicates removed |
| `processed/dev.jsonl` / `processed/test.jsonl` | The split of `full_dataset.jsonl` |

Regenerate with:

```bash
python data/split.py
```

## Schema

Each row has the fields of the raw files (`task_id`, `prompt`, `canonical_solution`, `test`, `text`, `declaration`, `example_test`, `buggy_solution`, `bug_type`, `failure_symptoms`, `entry_point`) plus:

- `source_dataset`: `humaneval`, `mbpp` or `quixbugs`.
- `universal_task_id`: `<source_dataset>/<task_id>`, e.g. `mbpp/Python/12`. Unique across the combined dataset.

## How the split is made

1. Exact duplicates are removed within each source. Two rows are duplicates if every field except `task_id` matches. The first one is kept.
2. The remaining rows are combined into `full_dataset.jsonl`.
3. 35% of the rows go to dev. The split is stratified by (`source_dataset`, `bug_type`), so dev and test have the same mix. It is reproducible with `SEED`. The percentage of rows attributed to dev can be modified in `config.py`

## Summary statistics 

| | HumanEval | MBPP | QuixBugs | **Total** |
|---|---:|---:|---:|---:|
| Rows in raw file | 164 | 533 | 40 | **737** |
| Exact duplicates removed | 0 | 3 | 0 | **3** |
| Rows in `full_dataset.jsonl` | 164 | 530 | 40 | **734** |
| Dev | 58 | 186 | 13 | **257** |
| Test | 106 | 344 | 27 | **477** |

### Bug types

| `bug_type` | HumanEval | MBPP | QuixBugs | **Total** |
|---|---:|---:|---:|---:|
| value misuse | 44 | 144 | 6 | **194** |
| missing logic | 33 | 122 | 15 | **170** |
| operator misuse | 25 | 131 | 10 | **166** |
| variable misuse | 22 | 133 | 7 | **162** |
| excess logic | 34 | 0 | 1 | **35** |
| function misuse | 6 | 0 | 1 | **7** |

### Failure symptoms

| `failure_symptoms` | HumanEval | MBPP | QuixBugs | **Total** |
|---|---:|---:|---:|---:|
| incorrect output | 160 | 521 | 38 | **719** |
| infinite loop | 3 | 5 | 2 | **10** |
| stackoverflow | 1 | 4 | 0 | **5** |

### Dev / test by source and bug type

| Source | `bug_type` | Dev | Test |
|---|---|---:|---:|
| HumanEval | excess logic | 12 | 22 |
| | function misuse | 2 | 4 |
| | missing logic | 12 | 21 |
| | operator misuse | 9 | 16 |
| | value misuse | 15 | 29 |
| | variable misuse | 8 | 14 |
| MBPP | missing logic | 43 | 79 |
| | operator misuse | 46 | 85 |
| | value misuse | 50 | 94 |
| | variable misuse | 47 | 86 |
| QuixBugs | excess logic | 0 | 1 |
| | function misuse | 0 | 1 |
| | missing logic | 5 | 10 |
| | operator misuse | 4 | 6 |
| | value misuse | 2 | 4 |
| | variable misuse | 2 | 5 |
