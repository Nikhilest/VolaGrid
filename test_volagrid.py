import json
import math
import unittest
from pathlib import Path

import volagrid as vg


class SurfaceTests(unittest.TestCase):
    def test_clean_mixture_is_consistent(self):
        clean, _ = vg.simulate(42)
        self.assertTrue(all(not item["count"] for item in vg.violations(vg.STRIKES, clean).values()))
        self.assertAlmostEqual(vg.call(100, 1, 0.2), 7.9655674554)

    def test_irregular_interpolation_and_chord(self):
        strikes = [90, 100, 120]
        quotes = [[vg.Quote(11, 13), None, vg.Quote(2, 4)]]
        self.assertEqual(vg.interpolate(strikes, quotes), [[12, 9, 3]])
        gaps = vg.violations(strikes, [[12, 9.5, 3]])
        self.assertEqual(gaps["convexity"], {"count": 1, "max_gap": 0.5})

    def test_butterfly_projection_has_known_solution(self):
        fitted, _ = vg.project([90, 100, 110], [[12, 8, 3]])
        for actual, expected in zip(fitted[0], [12 + 1/6, 8 - 1/3, 3 + 1/6]):
            self.assertAlmostEqual(actual, expected)

    def test_calendar_projection_pools_reversed_prices(self):
        fitted, _ = vg.project([100, 110], [[8, 4], [6, 2]])
        self.assertEqual(fitted, [[7, 3], [7, 3]])

    def test_bounds_and_vertical_spreads(self):
        strikes = [90, 100, 110]
        for row, name in [([9, 5, 2], "bounds"), ([12, 13, 3], "monotonicity"),
                          ([14, 3, 1], "slope_floor"), ([110, 100, 95], "bounds")]:
            with self.subTest(row=row):
                self.assertGreater(vg.violations(strikes, [row])[name]["count"], 0)
                fitted, _ = vg.project(strikes, [row])
                self.assertTrue(all(not x["count"] for x in vg.violations(strikes, fitted).values()))

    def test_feasible_input_is_unchanged(self):
        grid = [[12, 7, 3], [15, 10, 6]]
        self.assertEqual(vg.project([90, 100, 110], grid)[0], grid)

    def test_invalid_quotes_and_grids(self):
        q = vg.Quote(1, 2)
        for strikes, row in [([100, 100], [q, q]), ([100, 110], [q, None]),
                             ([100, 110], [q, vg.Quote(2, 1)]),
                             ([100, 110], [q, vg.Quote(0, math.nan)])]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                vg.interpolate(strikes, [row])

    def test_iteration_limit_is_explicit(self):
        with self.assertRaises(RuntimeError):
            vg.project([90, 100, 110], [[12, 8, 3]], max_sweeps=1)

    def test_saved_fixture_replays_without_truth(self):
        data = json.loads(Path(__file__).with_name("seed42.json").read_text(encoding="utf-8"))[0]
        quotes = [[vg.Quote(**q) if q else None for q in row] for row in data["quotes"]]
        baseline = vg.interpolate(data["strikes"], quotes)
        fitted, _ = vg.project(data["strikes"], baseline)
        self.assertEqual(baseline, data["baseline_prices"])
        for row, expected in zip(fitted, data["repaired_prices"]):
            for value, target in zip(row, expected):
                self.assertAlmostEqual(value, target, places=6)
        self.assertEqual(vg.score(fitted, quotes, data["truth"])["inside_spread"], 30)
        self.assertTrue(all(not item["count"] for item in vg.violations(data["strikes"], fitted).values()))

    def test_small_perturbation_does_not_expand_grid_distance(self):
        _, quotes = vg.simulate(42)
        original = vg.interpolate(vg.STRIKES, quotes)
        changed = [row.copy() for row in original]
        changed[1][6] += 0.01
        a, _ = vg.project(vg.STRIKES, original)
        b, _ = vg.project(vg.STRIKES, changed)
        distance = math.sqrt(sum((x-y)**2 for row, other in zip(a, b) for x, y in zip(row, other)))
        self.assertLessEqual(distance, 0.010001)


if __name__ == "__main__":
    unittest.main()
