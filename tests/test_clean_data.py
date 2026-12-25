"""Tests for clean_data.clean_sales using small synthetic frames.

Run from the repository root with:
    python -m unittest discover -s tests
"""

import unittest

import pandas as pd

from clean_data import clean_sales


def make_frame(rows):
    return pd.DataFrame(
        rows,
        columns=["Quantity Sold", "Unit Price (₹)", "Revenue (₹)"],
    )


class CleanSalesTests(unittest.TestCase):
    def test_drops_zero_and_negative_quantity_rows(self):
        df = make_frame(
            [
                (2, 50.0, 100.0),
                (0, 50.0, 0.0),
                (-1, 50.0, -50.0),
            ]
        )

        cleaned = clean_sales(df)

        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned.iloc[0]["Quantity Sold"], 2)

    def test_allows_one_paisa_of_rounding(self):
        # 3 x 33.333 = 99.999, recorded as 100.00 after rounding.
        df = make_frame([(3, 33.333, 100.0)])

        cleaned = clean_sales(df)

        self.assertEqual(len(cleaned), 1)

    def test_rejects_revenue_mismatch(self):
        df = make_frame([(2, 50.0, 90.0)])

        with self.assertRaises(ValueError):
            clean_sales(df)

    def test_rejects_missing_column(self):
        df = pd.DataFrame({"Quantity Sold": [1]})

        with self.assertRaises(ValueError):
            clean_sales(df)

    def test_does_not_modify_input(self):
        df = make_frame([(2, 50.0, 100.0), (0, 50.0, 0.0)])

        clean_sales(df)

        self.assertEqual(len(df), 2)
        self.assertNotIn("Expected Revenue", df.columns)


if __name__ == "__main__":
    unittest.main()
