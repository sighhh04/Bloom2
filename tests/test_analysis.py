"""Checks for the data transformations that determine the plotted estimates."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from analysis import build_analysis, regression


class RegressionTests(unittest.TestCase):
    def test_known_centered_slope(self):
        fit = regression([(-2, 6), (-1, 3), (0, 0), (1, -3), (2, -6)])
        self.assertEqual(fit["slope"], -3)
        self.assertEqual(fit["r"], -1)
        self.assertEqual(fit["low"], fit["high"])

    def test_constant_temperature_cannot_produce_sensitivity(self):
        self.assertIsNone(regression([(0, -2), (0, 0), (0, 2)]))


class AnalysisTests(unittest.TestCase):
    def test_pairing_annual_aggregation_and_site_centering(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with (root / "temperature_1950-2025.csv").open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["Name", "Longitude", "Latitude", "Year", "Month", "tmean_F"])
                for site, offset in [(1, 0), (2, 20), (3, 0)]:
                    for year in range(1951, 1956):
                        for month in (3, 4, 5, 6):
                            # Site 3 has only four complete years and is excluded.
                            if site == 3 and year == 1955 and month == 6:
                                continue
                            writer.writerow([f"S{site}", -100, 40, year, month, 50 + offset + year - 1951])
            with (root / "lilac_honeysuckle_redmaple.csv").open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["Site_ID", "State", "Site_Name", "Common_Name", "Individual_ID", "First_Yes_Year", "First_Yes_Month", "First_Yes_DOY"])
                for site, offset in [(1, 0), (2, 30), (3, 0), (999, 0)]:
                    for year in range(1951, 1956):
                        first = 120 + offset - 3 * (year - 1951)
                        # Same individual is reported twice; later report must not
                        # shift its annual first date. A second individual gets
                        # equal weight, not weight by number of reports.
                        for individual, day in [(1, first), (1, first + 8), (2, first + 2)]:
                            writer.writerow([site, "CO", f"Test {site}", "common lilac", individual, year, 4, day])
                        # Autumn flowering is outside the documented spring view.
                        writer.writerow([site, "CO", f"Test {site}", "common lilac", 3, year, 10, 290])
            result = build_analysis(root)
            lilac = result["species"][0]
            self.assertEqual(lilac["sites"], 2)
            self.assertEqual(len(lilac["points"]), 10)
            self.assertEqual(lilac["sensitivity"], 3)
            self.assertEqual(lilac["points"][0]["bloomDay"], 121)
            self.assertEqual(result["meta"]["pairedSites"], 2)
            self.assertEqual(result["species"][1]["fit"], None)
            for site in (1, 2):
                points = [p for p in lilac["points"] if p["site"] == site]
                self.assertAlmostEqual(sum(p["x"] for p in points), 0)
                self.assertAlmostEqual(sum(p["y"] for p in points), 0)
            self.assertEqual(lilac["warmingPerDecade"], 10)
            self.assertEqual(lilac["bloomEarlierPerDecade"], 30)
            json.dumps(result, allow_nan=False)

    def test_repository_data_are_consistent(self):
        result = build_analysis()
        self.assertEqual(result["meta"]["temperatureSites"], 414)
        self.assertEqual(len(result["species"]), 3)
        known_sites = {site["id"] for site in result["sites"]}
        for species in result["species"]:
            self.assertGreater(species["sensitivity"], 0)
            self.assertLessEqual(species["range"][0], species["sensitivity"])
            self.assertGreaterEqual(species["range"][1], species["sensitivity"])
            counts = {}
            identities = set()
            for point in species["points"]:
                self.assertIn(point["site"], known_sites)
                identity = (point["site"], point["year"])
                self.assertNotIn(identity, identities)
                identities.add(identity)
                counts[point["site"]] = counts.get(point["site"], 0) + 1
            self.assertTrue(all(count >= 5 for count in counts.values()))
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
