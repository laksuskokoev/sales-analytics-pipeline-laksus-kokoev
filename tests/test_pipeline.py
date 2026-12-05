"""Reconcile aggregate sales and catch inflation from a bad join."""
from pathlib import Path
import shutil
import tempfile
import unittest

import pandas as pd

from src.pipeline import ROOT, build, validate_inputs


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        shutil.copytree(ROOT / 'data', cls.root / 'data')
        cls.result = build(cls.root)

    def test_completed_and_noncompleted_orders_reconcile(self):
        tables = self.result
        row = tables['summary'].iloc[0]
        self.assertEqual(int(row.all_orders), 6000)
        self.assertEqual(int(row.completed_orders), 5207)
        self.assertEqual(int(tables['statuses'].orders.sum()), int(row.all_orders))
        self.assertEqual(int(tables['channels'].orders.sum()), int(row.all_orders))
        self.assertEqual(int(tables['daily'].completed_orders.sum()), int(row.completed_orders))

    def test_channel_outcomes_reconcile(self):
        channels = self.result['channels']
        statuses = self.result['statuses'].set_index('status').orders
        for state, rate in (
            ('completed', 'completion_rate_pct'),
            ('returned', 'return_share_pct'),
            ('cancelled', 'cancellation_share_pct'),
        ):
            col = f'{state}_orders'
            self.assertEqual(channels[col].sum(), statuses[state])
            expected = (100 * channels[col] / channels.orders).round(2)
            pd.testing.assert_series_equal(channels[rate], expected, check_names=False)
        pd.testing.assert_series_equal(
            channels[['completed_orders', 'returned_orders', 'cancelled_orders']].sum(axis=1),
            channels.orders, check_names=False,
        )

    def test_sales_reconcile_across_dimensions(self):
        row = self.result['summary'].iloc[0]
        self.assertEqual(row.net_sales, 29_767_800)
        self.assertEqual(row.product_contribution, 10_384_430)
        for dimension in ('daily', 'categories', 'channels'):
            with self.subTest(dimension=dimension):
                self.assertAlmostEqual(self.result[dimension].net_sales.sum(), row.net_sales, places=2)
        self.assertAlmostEqual(self.result['categories'].product_contribution.sum(),
                               row.product_contribution, places=2)

    def test_output_files(self):
        self.assertEqual(len(self.result['daily']), 90)
        for output in ('summary', 'daily', 'categories', 'channels', 'statuses'):
            self.assertTrue((self.root / 'reports' / f'{output}.csv').is_file())
        for output in ('daily_sales', 'category_contribution'):
            self.assertTrue((self.root / 'figures' / f'{output}.png').is_file())

    def test_duplicate_catalog_row_is_rejected(self):
        products = pd.read_csv(self.root / 'data' / 'products_synthetic.csv')
        orders = pd.read_csv(self.root / 'data' / 'orders_synthetic.csv')
        with self.assertRaisesRegex(ValueError, 'duplicate product_id'):
            validate_inputs(orders, pd.concat([products, products.iloc[:1]]))

    def test_missing_and_invalid_inputs_are_rejected(self):
        products = pd.read_csv(self.root / 'data' / 'products_synthetic.csv')
        orders = pd.read_csv(self.root / 'data' / 'orders_synthetic.csv')
        for change, message in (
            ({'quantity': -1}, 'positive integer'),
            ({'product_id': -1}, 'unknown product_id'),
            ({'order_date': 'not-a-date'}, 'invalid order_date'),
            ({'status': 'refunded'}, 'unknown status'),
        ):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                validate_inputs(orders.assign(**change), products)


if __name__ == '__main__':
    unittest.main()
