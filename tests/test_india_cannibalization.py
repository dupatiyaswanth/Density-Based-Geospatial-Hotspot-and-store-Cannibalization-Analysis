import unittest

import pandas as pd

from src.india import (
    analyze_india_orders,
    analyze_store_cannibalization,
    generate_india_synthetic_data,
)


class SyntheticIndiaDemoTests(unittest.TestCase):
    def test_synthetic_demo_contains_shared_service_area_orders(self) -> None:
        orders, stores = generate_india_synthetic_data(total_orders=2200)
        enriched, city_summary, _ = analyze_india_orders(orders, stores)
        ranking = analyze_store_cannibalization(enriched, stores)

        self.assertEqual(len(enriched), 2200)
        self.assertEqual(city_summary["city"].nunique(), 11)
        self.assertTrue((ranking["orders_in_both_radii"] > 0).any())
        self.assertGreater(float(ranking["cannibalization_index"].max()), 0.0)


class StoreCannibalizationTests(unittest.TestCase):
    def test_ranks_orders_inside_both_service_radii(self) -> None:
        orders = pd.DataFrame(
            {
                "city": ["Example", "Example"],
                "latitude": [0.0, 0.0],
                "longitude": [0.005, 1.0],
                "order_value": [250.0, 100.0],
                "assigned_store_id": ["A", "B"],
            }
        )
        stores = pd.DataFrame(
            {
                "store_id": ["A", "B"],
                "name": ["Store A", "Store B"],
                "city": ["Example", "Example"],
                "lat": [0.0, 0.0],
                "lon": [0.0, 0.01],
                "service_radius_km": [2.0, 2.0],
            }
        )

        ranking = analyze_store_cannibalization(orders, stores)

        self.assertEqual(len(ranking), 1)
        self.assertEqual(int(ranking.loc[0, "orders_in_both_radii"]), 1)
        self.assertEqual(float(ranking.loc[0, "gross_revenue_in_overlap"]), 250.0)
        self.assertGreater(float(ranking.loc[0, "cannibalization_index"]), 0.0)

    def test_rejects_missing_store_fields(self) -> None:
        orders = pd.DataFrame(
            {"city": ["Example"], "latitude": [0.0], "longitude": [0.0], "order_value": [100.0]}
        )
        stores = pd.DataFrame({"store_id": ["A"]})

        with self.assertRaisesRegex(ValueError, "Store data is missing required columns"):
            analyze_store_cannibalization(orders, stores)

    def test_returns_empty_ranking_when_no_city_has_two_stores(self) -> None:
        orders = pd.DataFrame(
            {"city": ["Example"], "latitude": [0.0], "longitude": [0.0], "order_value": [100.0]}
        )
        stores = pd.DataFrame(
            {
                "store_id": ["A"],
                "name": ["Store A"],
                "city": ["Example"],
                "lat": [0.0],
                "lon": [0.0],
                "service_radius_km": [2.0],
            }
        )

        ranking = analyze_store_cannibalization(orders, stores)

        self.assertTrue(ranking.empty)
        self.assertIn("cannibalization_index", ranking.columns)


if __name__ == "__main__":
    unittest.main()
