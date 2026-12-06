"""Tests for original raw catalogue coverage and optional budget reservation."""
from pathlib import Path
import unittest

import advisor as A
import full_catalog as C


class TestFullCatalogue(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = C.read_catalogue(Path(__file__).resolve().parents[1] / 'csv')
        cls.engine = A.load_engine()

    def test_all_original_categories_and_columns(self):
        self.assertEqual(len(self.data), 25)
        self.assertEqual(len(C.ADDON_CATEGORIES), 14)
        self.assertGreater(sum(len(frame) for frame in self.data.values()), 60000)
        self.assertIn('response_time', self.data['monitor'])
        self.assertIn('wireless', self.data['headphones'])
        self.assertIn('capacity_va', self.data['ups'])
        self.assertIn('resolution', self.data['monitor'])
        self.assertTrue(set(C.RAW_TO_ENGINE).issubset(self.data))

    def test_any_field_search(self):
        by_feature = C.search(self.data, 'monitor', attribute='panel_type', attribute_query='ips')
        self.assertGreater(len(by_feature), 0)
        self.assertTrue(by_feature['panel_type'].astype(str).str.contains('ips', case=False).all())
        combined = C.search(self.data, 'headphones', query='wireless')
        self.assertGreater(len(combined), 0)
        self.assertEqual(C.search(self.data, 'case-accessory', only_priced=True).shape[0], 0)

    def test_mentions_and_negative_requests(self):
        self.assertEqual(C.detect_addon_mentions('Need a webcam, headphones, speakers, but no UPS'),
                         ['headphones', 'speakers', 'webcam'])
        self.assertNotIn('headphones', C.detect_addon_mentions("No headphones, I've got one"))

    def test_addon_validation(self):
        self.assertIsNone(C.cheapest_addon(self.data, 'cpu'))  # core parts cannot override validation
        self.assertIsNone(C.cheapest_addon(self.data, 'case-accessory'))
        with self.assertRaises(ValueError):
            C.product_to_addon(self.data, 'monitor', 0)

    def test_budget_reserved_and_total_below_limit(self):
        addon = C.cheapest_addon(self.data, 'headphones')
        result, violations = C.recommend_with_addons(self.engine, {
            'use_case':'office', 'budget':3000, 'currency':'MYR',
            'ram_gb':16, 'storage_gb':500,
        }, [addon])
        self.assertTrue(result['ok'])
        self.assertFalse(violations)
        self.assertTrue(any(item['category'] == 'headphones' for item in result['items']))
        self.assertLess(result['total_myr'], 3000)
        self.assertAlmostEqual(result['budget_myr'], 3000)
        self.assertAlmostEqual(result['add_on_total_myr'], addon['price_myr'])

    def test_insufficient_budget(self):
        addon = C.cheapest_addon(self.data,'ups')
        result, violations = C.recommend_with_addons(self.engine, {
            'use_case':'office', 'budget':100, 'currency':'MYR',
        }, [addon])
        self.assertFalse(result['ok'])
        self.assertIn('accessories', result['message'])

if __name__ == '__main__':
    unittest.main()
