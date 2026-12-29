import unittest

from quantlab.synthetic import BUDGET, layer_choices, sum_errors


class SyntheticTests(unittest.TestCase):
    def test_packed_sizes_and_outputs(self):
        self.assertEqual(
            layer_choices(),
            [
                (6, 6, 35, 70, 13),
                (3, 6, 47, 60, 3),
                (6, 3, 37, 66.5, 9.5),
                (3, 3, 49, 57, 0),
            ],
        )

    def test_budget_changes_the_best_choice(self):
        rows = layer_choices()
        affordable = [row for row in rows if row[2] <= BUDGET]
        self.assertEqual(min(affordable, key=lambda row: row[-1])[:2], (3, 6))
        self.assertEqual(min(rows, key=lambda row: row[-1])[:2], (3, 3))

    def test_smaller_vector_error_can_increase_sum_error(self):
        coarse, fine = sum_errors()
        self.assertEqual(coarse, (4, 1 / 8, 10, 0))
        self.assertEqual(fine, (2, 1 / 16, 9.75, 0.25))
        self.assertLess(fine[1], coarse[1])
        self.assertGreater(fine[3], coarse[3])
