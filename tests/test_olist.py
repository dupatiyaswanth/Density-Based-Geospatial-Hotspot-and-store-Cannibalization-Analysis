import unittest

import pandas as pd

from src.olist import analyze_olist_geolocation, build_olist_map, load_olist_csv


class OlistLoaderTests(unittest.TestCase):
    def test_load_olist_csv_requires_expected_columns(self) -> None:
        csv_bytes = b"geolocation_lat,geolocation_lng\n-23.5,-46.6\n"

        with self.assertRaisesRegex(ValueError, "missing required columns"):
            load_olist_csv(csv_bytes)

    def test_load_olist_csv_reads_valid_schema(self) -> None:
        csv_bytes = (
            b"geolocation_zip_code_prefix,geolocation_lat,geolocation_lng,"
            b"geolocation_city,geolocation_state\n"
            b"01001,-23.5505,-46.6333,Sao Paulo,SP\n"
        )

        frame = load_olist_csv(csv_bytes)

        self.assertEqual(len(frame), 1)
        self.assertEqual(set(frame.columns), {
            "geolocation_zip_code_prefix",
            "geolocation_lat",
            "geolocation_lng",
            "geolocation_city",
            "geolocation_state",
        })


class OlistAnalysisTests(unittest.TestCase):
    def setUp(self) -> None:
        self.raw_df = pd.DataFrame(
            {
                "geolocation_zip_code_prefix": ["01001", "01001", "20010", "30140"],
                "geolocation_lat": [-23.5505, -23.5506, -22.9068, -19.9191],
                "geolocation_lng": [-46.6333, -46.6334, -43.1729, -43.9386],
                "geolocation_city": ["Sao Paulo", "Sao Paulo", "Rio", "Belo Horizonte"],
                "geolocation_state": ["SP", "SP", "RJ", "MG"],
            }
        )

    def test_rejects_invalid_dbscan_parameters(self) -> None:
        with self.assertRaisesRegex(ValueError, "eps_km must be positive"):
            analyze_olist_geolocation(self.raw_df, eps_km=0)

        with self.assertRaisesRegex(ValueError, "min_samples must be at least one"):
            analyze_olist_geolocation(self.raw_df, min_samples=0)

    def test_analysis_aggregates_locations_and_returns_outputs(self) -> None:
        locations, cluster_summary, zone_summary, model_selection, summary = (
            analyze_olist_geolocation(
                self.raw_df,
                eps_km=100.0,
                min_samples=2,
                random_state=42,
            )
        )

        self.assertEqual(len(locations), 3)
        self.assertEqual(int(summary["raw_rows"]), 4)
        self.assertEqual(int(summary["valid_rows"]), 4)
        self.assertEqual(int(summary["unique_zip_locations"]), 3)
        self.assertIn("source_records", locations.columns)
        self.assertIn("dbscan_label", locations.columns)
        self.assertIn("gmm_label", locations.columns)
        self.assertFalse(cluster_summary.empty)
        self.assertFalse(zone_summary.empty)
        self.assertFalse(model_selection.empty)

    def test_map_escapes_uploaded_city_and_state_html(self) -> None:
        locations = pd.DataFrame(
            {
                "latitude": [-23.5505],
                "longitude": [-46.6333],
                "source_records": [1],
                "geolocation_zip_code_prefix": ["01001"],
                "city": ["<script>alert(1)</script>"],
                "geolocation_state": ["SP"],
                "dbscan_label": [-1],
                "dbscan_role": ["noise"],
                "gmm_label": [0],
                "max_prob": [1.0],
            }
        )
        zones = pd.DataFrame(
            {
                "zone_id": [0],
                "zip_prefixes": [1],
                "source_records": [1],
                "mean_probability": [1.0],
                "centroid_lat": [-23.5505],
                "centroid_lon": [-46.6333],
            }
        )

        map_html = build_olist_map(locations, zones)

        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", map_html)
        self.assertNotIn("<script>alert(1)</script>", map_html)


if __name__ == "__main__":
    unittest.main()
