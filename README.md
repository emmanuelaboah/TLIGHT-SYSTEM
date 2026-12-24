# TLIGHT · Process anomaly detection

TLIGHT compares three approaches to detecting anomalies in a traffic light controller. A one-class SVM, an Isolation Forest and a one-class neural network each learn from 41,580 observations across 36 features. Five test sets show how often each detector raises false alarms or misses anomalies.

[Paper](https://doi.org/10.3390/jcp2020012) · [Dataset](Dataset/) · [Methods](Algorithms/) · [Results CSV](docs/reference.csv)

![False alarm and miss rates across five TLIGHT test sets. The exact-match baseline makes seven false alarms and misses one anomaly.](images/error-rates.png)

## Reading the comparison

The chart shows a new offline evaluation using the [published study](https://doi.org/10.3390/jcp2020012) as a starting point. Sets 1 and 2 both contain 10% anomalies, yet Isolation Forest misses 284 of 500 anomalies in set 1 and none of 700 in set 2. Comparing the two error rates helps explain what overall accuracy hides.

The exact-match baseline flags any state absent from training. Most normal test rows repeat known states. See the [evaluation methods](Algorithms/) for model settings and [state overlap](Dataset/) for the counts.

## How much does a missed anomaly cost?

Test set 4 illustrates why the error counts matter. Suppose a false alarm costs one unit and a miss costs *c* units. Compute the total as `false alarms + c × misses` on the same 15,000 rows.

| Detector | False alarms | Misses | Cost at c = 1 | Cost at c = 2 |
| --- | ---: | ---: | ---: | ---: |
| One-class SVM | 1,260 | 64 | 1,324 | 1,388 |
| Isolation Forest | 512 | 1,663 | 2,175 | 3,838 |
| One-class network | 633 | 537 | 1,170 | 1,707 |
| Exact match | 4 | 0 | 4 | 4 |

Among the three learned detectors, the network has the lowest cost when both errors count equally. Doubling the cost of a miss favors the SVM. It raises 627 more false alarms than the network but misses 473 fewer anomalies.

The exact-match baseline benefits from [repeated states](Dataset/). Only four normal rows in this split have a state absent from training. Both cost ratios are illustrative. For a deployment decision, choose costs using the application’s requirements and compare detectors on separate validation data.

## Run locally

With Python 3.12 and uv, run from the repository root. Both data archives are already included. The benchmark uses only the CSVs and runs offline after dependency installation.

```sh
uv sync --locked
uv run --locked python check_dataset.py
uv run --locked python -m unittest
uv run --locked python benchmark.py
```

The benchmark writes per-set counts to `results/metrics.csv` and the chart to `results/error-rates.png`. Use `--output another-directory` to keep a separate run. For a data-only audit, `python check_dataset.py` uses the standard library.

## Metrics and test sets

**False alarm rate** is the fraction of normal rows flagged as anomalous. **Miss rate** is the fraction of anomalies classified as normal. The [reference CSV](docs/reference.csv) includes both denominators, raw error counts and the number of scores exactly at the threshold.

| Set | Rows | Anomalies | Share | Distinct states |
| --- | ---: | ---: | ---: | ---: |
| 1 | 5,000 | 500 | 10% | 64 |
| 2 | 7,000 | 700 | 10% | 40 |
| 3 | 13,130 | 2,626 | 20% | 49 |
| 4 | 15,000 | 4,500 | 30% | 99 |
| 5 | 18,269 | 9,133 | 49.99% | 114 |

The [controller project](TLIGHT_experiment/) provides historical context. It is independent of the Python benchmark. For a related visualization of decision margins, see [Decision Score Histogram](https://github.com/emmanuelaboah/Decision-Score-Histogram).

## Publication

Emmanuel Aboah Boateng and J. W. Bruce (2022). [Unsupervised Machine Learning Techniques for Detecting PLC Process Control Anomalies](https://doi.org/10.3390/jcp2020012). *Journal of Cybersecurity and Privacy*, 2(2), 220–244.
