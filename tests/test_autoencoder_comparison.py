import unittest

from autoencoder.compare import compare


class ComparisonTest(unittest.TestCase):
    def test_alignment_and_incomplete_reports(self):
        def row(seed, value):
            return {
                "seed": seed,
                "mae": value,
                "rmse": value,
                "rows": 10,
                "split": "validation",
                "preprocessor_hash": "shared",
                "pair_id": "validation-pair",
            }

        left = [row(1, 2), row(2, 6), row(3, 3)]
        right = [row(3, 3), row(2, 5), row(1, 3)]
        result = compare(left, right, [1, 2, 3])
        self.assertEqual(result["candidate_minus_reference_mae"], {1: -1, 2: 1, 3: 0})
        self.assertEqual(result["sample_sd"], 1)
        for bad in (
            right[:2],
            [dict(r, pair_id=None) for r in right],
            right + right[:1],
            [*right[:2], dict(right[2], split="test")],
        ):
            with self.assertRaises(ValueError):
                compare(left, bad, [1, 2, 3])
