"""Tests for coordinate pairing, physical calibration and geometry-controlled analysis."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from metadata import assign_grid, parse_condition
from pairs import build_pairs
from records import measure_pair
from measure import measure
from spatial import analyze


def condition(x=0, y=0, field=1.999):
    return (f"Chip_number 0,0\nChip_coordinate {x} um, {y} um\n"
            f"Wafer_coordinate -123.5 um, 200.25 um\nField_Size {field} um, {field} um\nPixel 512,512\n")


def panel(effects=None):
    xy = [(-2, 0), (0, -2), (0, 0), (0, 2), (2, 0)]
    rows = []
    for i, (x, y) in enumerate(xy):
        for design in range(1, 5):
            effect = effects[i] if effects is not None else 3*x - 2*y
            rows.append({"chip": f"c{i}", "grid_col": design, "grid_row": 1,
                         "pre_wafer_x_um": (100+x)*1000, "pre_wafer_y_um": (100+y)*1000,
                         "pre_ok": True, "post_ok": True, "pre_connected": False, "post_connected": False,
                         "d_width": 1000*design + effect, "d_gap": -100*design + effect})
    return rows


class MetadataTests(unittest.TestCase):
    def test_signed_coordinates_and_image_calibration(self):
        s = parse_condition(condition(-50, 20, 2), "pre", "a")
        self.assertEqual(s["wafer_x_um"], -123.5)
        self.assertEqual(s["cx"], -50)
        self.assertEqual(s["nm_per_px"], 2000/512)

    def test_quantized_grid_tolerance_and_off_grid_rejection(self):
        sites = [parse_condition(condition(), "pre", "a"), parse_condition(condition(50, 51), "pre", "b"),
                 parse_condition(condition(), "post", "a")]
        assign_grid(sites)
        self.assertEqual((sites[1]["grid_col"], sites[1]["grid_row"]), (2, 2))
        sites[1]["cx"] = 65
        with self.assertRaises(ValueError):
            assign_grid(sites)

    def test_missing_acquisition_is_actionable(self):
        with self.assertRaisesRegex(ValueError, "No post"):
            assign_grid([parse_condition(condition(), "pre", "a")])

    def test_pairing_uses_location_not_reused_filename(self):
        sites = [parse_condition(condition(), "pre", "a"), parse_condition(condition(50), "post", "a"),
                 parse_condition(condition(), "post", "b")]
        pairs = build_pairs(assign_grid(sites), {"b": {"hitachi_width": 50, "hitachi_gap": 60}})
        self.assertEqual(pairs[0]["post_image"], "b")
        self.assertEqual(pairs[0]["hitachi_width"], 50)
        sites.append(dict(sites[2], image="duplicate"))
        self.assertEqual(build_pairs(sites, {})[0]["pair_status"], "ambiguous_post")


class MeasurementTests(unittest.TestCase):
    @staticmethod
    def mask():
        m = np.zeros((512, 512), bool)
        m[50:470, 350:400] = True
        m[240:260, :250] = True
        return m

    def test_known_pixel_geometry_to_nm(self):
        m = measure(self.mask(), 2)
        self.assertTrue(m["ok"])
        self.assertEqual(m["width"], 100)
        self.assertEqual(m["gap"], 200)

    def test_pre_post_use_their_own_calibration(self):
        pair = {"pre_nm_per_px": 2, "post_nm_per_px": 4}
        row = measure_pair(pair, {"pre": self.mask(), "post": self.mask()})
        self.assertEqual(row["d_width"], 100)
        self.assertEqual(row["d_gap"], 200)

    def test_missing_post_preserves_failure_without_fabricated_bias(self):
        row = measure_pair({"pre_nm_per_px": 2}, {"pre": self.mask()})
        self.assertFalse(row["post_ok"])
        self.assertEqual(row["d_width"], "")


class SpatialTests(unittest.TestCase):
    def test_known_gradient_is_recovered_and_held_out(self):
        result = analyze(panel(), bootstrap_samples=50)
        model = result["metrics"]["width"]["model"]
        np.testing.assert_allclose(model["coefficients"], [0, 3, -2], atol=1e-10)
        self.assertLess(model["loco_plane_rmse_nm"], 1e-10)

    def test_unbalanced_geometry_does_not_invent_location_effect(self):
        rows = panel([0]*5)
        rows = [r for r in rows if not (r["chip"] == "c0" and r["grid_col"] == 4)]
        result = analyze(rows, bootstrap_samples=50)["metrics"]["width"]
        self.assertEqual(len(result["common"]), 3)
        np.testing.assert_allclose(result["offsets"], 0, atol=1e-10)
        self.assertNotEqual(result["entries"][0]["raw_bias_mean_nm"], result["entries"][1]["raw_bias_mean_nm"])

    def test_holdout_does_not_use_test_chip_in_design_baseline(self):
        model = analyze(panel([0, 0, 50, 0, 0]), bootstrap_samples=50)["metrics"]["width"]["model"]
        self.assertAlmostEqual(model["loco_baseline_rmse_nm"], 25)

    def test_connected_gaps_and_failed_measurements_are_excluded(self):
        rows = panel()
        rows[0]["post_connected"] = True
        rows[1]["pre_ok"] = False
        result = analyze(rows, bootstrap_samples=50)
        self.assertEqual(len(result["metrics"]["width"]["common"]), 3)
        self.assertEqual(len(result["metrics"]["gap"]["common"]), 2)

    def test_no_common_design_and_collinear_locations_do_not_fit(self):
        rows = panel()
        for r in rows:
            r["pre_wafer_y_um"] = 0
        result = analyze(rows, bootstrap_samples=50)
        self.assertIsNone(result["metrics"]["width"]["model"])
        rows = [r for r in rows if r["chip"] != "c0" or r["grid_col"] == 1]
        rows = [r for r in rows if r["chip"] != "c1" or r["grid_col"] == 2]
        self.assertEqual(analyze(rows, bootstrap_samples=50)["metrics"]["width"]["common"], [])

    def test_duplicate_observations_are_rejected(self):
        rows = panel()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            analyze(rows + [rows[0]], bootstrap_samples=50)


if __name__ == "__main__":
    unittest.main()
