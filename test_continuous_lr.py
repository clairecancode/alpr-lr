import csv
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from continuous_lr import comparisons, read_images, estimate, FIELDS
from extract_quality import measure


class ContinuousTests(unittest.TestCase):
    def test_exhaustive_unique_plates(self):
        x = np.array([1., 2., 3., 4.])
        rows = [("1", "ABC123", "ABC128", x),
                ("2", "ABC128", "ABC128", x),
                ("3", "ABC128", "", x)]
        trials = list(comparisons(rows))
        self.assertEqual(trials[0][3], {"one_edit": 1})
        self.assertEqual(trials[0][4], {"exact": 1})
        self.assertEqual(trials[2][4], {"no_read": 1})
        self.assertTrue(all(sum(t[4].values()) == 1 for t in trials))

    def test_reject_split_leakage(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.csv"
            with path.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(FIELDS)
                for split in ("train", "test"):
                    writer.writerow((split, "ABC123", "ABC123", 100, 120, 90, 30, split))
            with self.assertRaisesRegex(ValueError, "both splits"):
                read_images(path)

    def test_no_read_is_uninformative(self):
        self.assertEqual(estimate({}, "no_read", None)["lr"], 1.0)

    def test_measure_constant_crop(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "crop.png"
            Image.new("L", (12, 6), 100).save(path)
            self.assertEqual(measure(path), [0.0, 100.0, 12, 0.0])


if __name__ == "__main__":
    unittest.main()
