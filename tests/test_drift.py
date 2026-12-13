import unittest

import pandas as pd

from scripts.drift_report import report


class DriftTest(unittest.TestCase):
    def test_flags_only_the_column_that_moved(self):
        reference = pd.read_csv("notebook/data.csv", nrows=20000)
        same = report(reference, reference).set_index("column")
        self.assertTrue((same.psi < 1e-9).all())
        moved = report(reference, reference.assign(Annual_Premium=reference.Annual_Premium * 2)).set_index("column")
        self.assertEqual(moved.loc["Annual_Premium", "status"], "investigate")
        self.assertEqual(moved.loc["Age", "status"], "stable")


if __name__ == "__main__":
    unittest.main()
