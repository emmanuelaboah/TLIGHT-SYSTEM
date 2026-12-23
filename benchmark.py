"""Fit on the archived training table once, then evaluate all five TLIGHT test sets."""

import argparse
import csv
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import OneClassSVM

from Algorithms.OCNN.tlight_ocnn import OneClassNetwork, fit_ocnn
from check_dataset import records


@dataclass(frozen=True)
class Result:
    split: int
    model: str
    normal: int
    anomalies: int
    false_alarms: int
    misses: int
    ties: int

    @property
    def false_alarm_rate(self):
        return self.false_alarms / self.normal

    @property
    def miss_rate(self):
        return self.misses / self.anomalies


def evaluate(split, model, labels, margins, *, ties_anomalous=False):
    """Normal is +1. Track operational errors explicitly to avoid label ambiguity."""
    if margins.shape != labels.shape or labels.ndim != 1 or not np.isfinite(margins).all():
        raise ValueError("Each label needs one finite decision score")
    if set(labels) != {-1, 1}:
        raise ValueError("Both normal and anomalous classes are required")
    flagged = margins <= 0 if ties_anomalous else margins < 0
    normal = labels == 1
    return Result(
        split,
        model,
        int(normal.sum()),
        int((~normal).sum()),
        int((normal & flagged).sum()),
        int((~normal & ~flagged).sum()),
        int((margins == 0).sum()),
    )


def train_models(x):
    """Published hyperparameters, with explicit random seeds for this run."""
    return {
        "One-class SVM": OneClassSVM(kernel="poly", degree=3, coef0=4, nu=0.1, gamma=0.1).fit(x),
        "Isolation Forest": IsolationForest(
            n_estimators=156,
            max_samples=180,
            max_features=10,
            contamination=0.05,
            random_state=42,
            n_jobs=1,
        ).fit(x),
        "One-class network": fit_ocnn(x),
    }


def evaluate_tables(train, tables):
    seen = set(map(tuple, train))
    scaler = MinMaxScaler()
    models = train_models(scaler.fit_transform(train))
    for split, table in tables:
        x, labels = table[:, :-1], table[:, -1]
        # Identical inputs have identical scores. Restore original multiplicities
        # before counting errors, including rows with different labels.
        states, inverse = np.unique(x, axis=0, return_inverse=True)
        scaled = scaler.transform(states)
        for name, model in models.items():
            margins = model.decision_function(scaled)[inverse]
            yield evaluate(
                split, name, labels, margins, ties_anomalous=isinstance(model, OneClassNetwork)
            )

        membership = np.array([1 if tuple(row) in seen else -1 for row in states])
        yield evaluate(split, "Exact match", labels, membership[inverse])


def run():
    train = np.asarray(list(records()))
    tables = ((split, np.asarray(list(records(split)))) for split in range(1, 6))
    return list(evaluate_tables(train, tables))


def write_results(results, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(results[0])), lineterminator="\n")
        writer.writeheader()
        writer.writerows(asdict(row) for row in results)


if __name__ == "__main__":
    from report import error_chart

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    output = parser.parse_args().output
    results = run()
    write_results(results, output / "metrics.csv")
    error_chart(results).savefig(output / "error-rates.png", dpi=160)
    for row in results:
        print(
            f"{row.split}  {row.model:20}  false alarms {row.false_alarm_rate:7.2%}  "
            f"misses {row.miss_rate:7.2%}  ties {row.ties:,}"
        )
