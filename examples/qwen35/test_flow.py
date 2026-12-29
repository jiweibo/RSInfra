"""Exercise prediction joins without weights or the fixed 18-round fixture."""

import unittest
from copy import deepcopy

from check_flow import verify_predictions


class PredictionTests(unittest.TestCase):
    def setUp(self):
        def at(version, length):
            return dict(seq="reader", epoch=3, version=version, length=length)

        self.summary = dict(draft=[9, 8, 7], accepted=1, correction=5)
        self.steps = [
            ("prefill", at(0, 0), [1], at(1, 1), 6),
            ("prefill", at(1, 1), [4, 3], at(2, 3), 9),
            ("trial", at(2, 3), [9, 8, 7], None, None),
            ("replay", at(2, 3), [9], at(3, 4), 5),
            ("decode", at(3, 4), [5], at(4, 5), 2),
        ]

    def test_known_prefill_need_not_consume_greedy_prediction(self):
        verify_predictions(self.summary, self.steps)

    def test_equal_tokens_do_not_replace_view_identity(self):
        for field in ("seq", "epoch", "version", "length"):
            for index in (2, 3, 4):
                steps = deepcopy(self.steps)
                steps[index][1][field] = "other" if field == "seq" else 99
                with self.subTest(field=field, index=index), self.assertRaises(ValueError):
                    verify_predictions(self.summary, steps)

    def test_independent_correction_and_consumption(self):
        for index, field, value in ((1, 4, 0), (3, 4, 7), (4, 2, [7]), (4, 0, "prefill")):
            steps = [list(step) for step in self.steps]
            steps[index][field] = value
            with self.subTest(index=index, field=field), self.assertRaises(ValueError):
                verify_predictions(self.summary, steps)
        with self.assertRaises(ValueError):
            verify_predictions(self.summary, self.steps[:-1])
        with self.assertRaises(ValueError):
            verify_predictions({**self.summary, "correction": 7}, self.steps)


if __name__ == "__main__":
    unittest.main(verbosity=2)
