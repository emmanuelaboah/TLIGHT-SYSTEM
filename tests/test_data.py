import csv
import unittest
from collections import Counter
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZipFile

from check_dataset import FEATURES, read_table, records


def parse(header, *rows):
    text = StringIO()
    csv.writer(text).writerows([header, *rows])
    with ZipFile(BytesIO(), "w") as archive:
        archive.writestr("data.csv", text.getvalue())
        return list(read_table(archive, "data.csv", labeled=True))


class DataTests(unittest.TestCase):
    def test_optional_index_keeps_first_feature(self):
        row = (7, *([0] * 35), -1)
        for prefix, index in (((), ()), (("",), (123,))):
            self.assertEqual(parse((*prefix, *FEATURES, "class"), (*index, *row)), [row])

    def test_invalid_records(self):
        header = (*FEATURES, "class")
        valid = (*([0] * 36), 1)
        for rows in (
            (header,),
            (header, valid[:-1]),
            (header, (*valid[:-1], 0)),
            (header, ("nan", *valid[1:])),
            (header, ("bad", *valid[1:])),
            ((*reversed(FEATURES), "class"), valid),
            ((*FEATURES, "label"), valid),
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                parse(*rows)

    def test_split_identifiers(self):
        for split in (-1, 6, 2.0, True):
            with self.subTest(split=split), self.assertRaises(ValueError):
                list(records(split))

    def test_archived_counts_and_state_overlap(self):
        train = Counter(records())
        self.assertEqual((train.total(), len(train)), (41580, 64))
        expected = [
            (5000, 500, 0, 0),
            (7000, 700, 0, 0),
            (13130, 2626, 0, 0),
            (15000, 4500, 4, 0),
            (18269, 9133, 3, 1),
        ]
        path = Path(__file__).resolve().parents[1] / "docs" / "reference.csv"
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 4 * len(expected))
        for split, reference in enumerate(expected, 1):
            counts = Counter((r[-1], r[:-1] in train) for r in records(split))
            self.assertEqual(
                (
                    counts.total(),
                    counts[-1, True] + counts[-1, False],
                    counts[1, False],
                    counts[-1, True],
                ),
                reference,
            )
            published = {row["model"]: row for row in rows if int(row["split"]) == split}
            self.assertEqual(
                set(published),
                {"One-class SVM", "Isolation Forest", "One-class network", "Exact match"},
            )
            total, anomalies, false_alarms, misses = reference
            for row in published.values():
                self.assertEqual(int(row["normal"]), total - anomalies)
                self.assertEqual(int(row["anomalies"]), anomalies)
            self.assertEqual(int(published["Exact match"]["false_alarms"]), false_alarms)
            self.assertEqual(int(published["Exact match"]["misses"]), misses)
