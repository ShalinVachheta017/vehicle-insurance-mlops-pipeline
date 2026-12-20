"""Call list, monitoring and A/B test."""
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from scripts.ab_test import assign, read, sample_size
from scripts.monitor import check
from scripts.score_customers import choose_calls

DATA = pd.read_csv("notebook/data.csv", nrows=40000)


def rule(x):
    return ((x.Previously_Insured == 0) & (x.Vehicle_Damage_Yes == 1)).to_numpy()


MODEL = SimpleNamespace(predict=rule, predict_proba=lambda x: np.where(rule(x), 0.25, 0.01))


class CallListTest(unittest.TestCase):
    def test_minimum_share_reaches_every_age_group(self):
        age = np.repeat([20, 40, 70], 100)
        p = np.concatenate([np.linspace(0, 0.1, 100), np.linspace(0.5, 0.9, 100), np.linspace(0, 0.1, 100)])
        self.assertEqual(choose_calls(p, age, 50)[age != 40].sum(), 0)
        chosen = choose_calls(p, age, 50, min_share=0.10)
        self.assertEqual(chosen.sum(), 50)
        self.assertEqual([chosen[age == a].sum() for a in (20, 40, 70)], [10, 30, 10])
        self.assertTrue(chosen[99])  # the best of the young group
        with self.assertRaises(ValueError):
            choose_calls(p, age, 10, min_share=0.10)


class MonitorTest(unittest.TestCase):
    reference, batch = DATA[:20000], DATA[20000:]

    def test_similar_customers_raise_no_alert(self):
        self.assertEqual(check(self.reference, self.batch, MODEL)["alerts"], [])

    def test_younger_customers_raise_data_and_prediction_alerts(self):
        alerts = check(self.reference, self.batch[self.batch.Age <= 30].drop(columns="Response"), MODEL)["alerts"]
        self.assertIn("data drift in Age", alerts)
        self.assertIn("prediction drift", alerts)

    def test_only_real_answers_reveal_changed_behaviour(self):
        changed = self.batch.assign(Response=self.batch.Response * (np.arange(len(self.batch)) % 3 == 0))
        self.assertEqual(check(self.reference, changed.drop(columns="Response"), MODEL)["alerts"], [])
        self.assertEqual(check(self.reference, changed, MODEL)["alerts"], ["real results below expectation"])

    def test_same_customer_should_keep_the_same_answer(self):
        self.assertEqual(check(self.reference, self.batch, MODEL, self.batch)["flipped_share"], 0)
        broken = self.batch.assign(Vehicle_Damage=np.where(self.batch.id % 5 == 0, "No", self.batch.Vehicle_Damage))
        self.assertIn("unstable answers", check(self.reference, broken, MODEL, self.batch)["alerts"])
        with self.assertRaises(ValueError):
            check(self.reference, self.batch, MODEL, self.reference)


class ABTest(unittest.TestCase):
    def test_size_matches_the_plan(self):
        self.assertEqual(sample_size(0.05, 0.20), 8158)

    def test_assignment_and_reading(self):
        groups = assign(DATA, DATA.Response * 1.0, 2000)
        self.assertEqual(groups.group.value_counts().to_dict(), {"A": 2000, "B": 2000})
        self.assertFalse(groups.index.duplicated().any())
        same = read(groups.assign(bought=np.tile([0, 0, 0, 1], 1000)))["A against B"]
        self.assertLess(same["low"], 0)
        self.assertGreater(same["high"], 0)
        better = read(groups.assign(bought=np.where(groups.group == "A", groups.Response, 0)))
        self.assertGreater(better["A against B"]["low"], 0)
        self.assertTrue(better["split_ok"])
        self.assertFalse(read(groups.assign(bought=0).iloc[:3500])["split_ok"])


if __name__ == "__main__":
    unittest.main()
