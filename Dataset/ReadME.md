# TLIGHT data layout

The training and test tables use the same 36 features in the same order. The [reader](../check_dataset.py) validates that order before discarding the optional index. It reads specific CSV members directly from the ZIP files.

| Archive | CSV member | Schema |
| --- | --- | --- |
| [train_data.zip](train_data.zip) | `train_data/train_dataset.csv` | Index and 36 features |
| [test_data.zip](test_data.zip) | `test_data/test_set_1.csv` | Index, 36 features and class |
| [test_data.zip](test_data.zip) | `test_data/test_set_2.csv` through `test_set_5.csv` | 36 features and class |

Dropping the first column unconditionally would remove `M_0` from test sets 2–5. The final test column is `class` (+1 normal, −1 anomalous). Only the evaluation step uses that column.

## State overlap

A state is the ordered tuple of all 36 numeric feature values. The index and class are excluded. The training set contains 64 distinct states. Run `python check_dataset.py` from the repository root to verify the counts.

| Set | Normal rows absent from training | Anomalous rows present in training |
| --- | ---: | ---: |
| 1 | 0 | 0 |
| 2 | 0 | 0 |
| 3 | 0 | 0 |
| 4 | 4 | 0 |
| 5 | 3 | 1 |

These are counts of observations, including repeats. See [evaluation methods](../Algorithms/) for details on the exact-match baseline.
