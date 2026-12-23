"""Validate TLIGHT CSVs in their archives with only the Python standard library."""

import csv
from collections import Counter
from io import TextIOWrapper
from math import isfinite
from pathlib import Path
from zipfile import ZipFile

DATA = Path(__file__).resolve().parent / "Dataset"
FEATURES = (
    "M_0",
    "p_green",
    "p_red",
    "p_left",
    "p_right",
    "v_green",
    "v_red",
    "v_yel",
    *(
        f"T{timer}_{i}"
        for timer, width in ((2, 4), (3, 11), (4, 7), (5, 4), (6, 2))
        for i in range(width)
    ),
)


def read_table(archive, member, *, labeled):
    """Yield validated numeric records without the optional CSV index."""
    expected = (*FEATURES, "class") if labeled else FEATURES
    with archive.open(member) as stream, TextIOWrapper(stream, encoding="utf-8-sig") as file:
        rows = csv.reader(file, strict=True)
        header = next(rows, [])
        start = 1 if header[:1] == [""] else 0
        if tuple(header[start:]) != expected:
            raise ValueError(f"{member}: unexpected feature order or class column")
        count = 0
        for count, row in enumerate(rows, 1):
            try:
                values = tuple(map(float, row))
            except ValueError as exc:
                raise ValueError(f"{member}:{count + 1}: nonnumeric value") from exc
            if len(values) != len(header) or not all(map(isfinite, values)):
                raise ValueError(f"{member}:{count + 1}: invalid numeric record")
            if labeled and values[-1] not in (-1, 1):
                raise ValueError(f"{member}:{count + 1}: unexpected class")
            yield values[start:]
        if not count:
            raise ValueError(f"{member}: no data")


def records(split=0):
    """Split 0 contains training features. Splits 1–5 include a final label."""
    if type(split) is not int or split not in range(6):
        raise ValueError("Expected 0 for training or 1–5 for testing")
    if split:
        filename, member = "test_data.zip", f"test_data/test_set_{split}.csv"
    else:
        filename, member = "train_data.zip", "train_data/train_dataset.csv"
    with ZipFile(DATA / filename) as archive:
        yield from read_table(archive, member, labeled=bool(split))


def main():
    training = Counter(records())
    print(f"Train: {training.total():,} rows, {len(FEATURES)} features, {len(training)} states")
    for split in range(1, 6):
        counts = Counter((row[-1], row[:-1] in training) for row in records(split))
        anomalies = counts[-1, True] + counts[-1, False]
        print(
            f"Test {split}: {counts.total():,} rows, {anomalies:,} anomalies, "
            f"{counts[1, False]} unseen normal rows, {counts[-1, True]} seen anomalous rows"
        )


if __name__ == "__main__":
    main()
