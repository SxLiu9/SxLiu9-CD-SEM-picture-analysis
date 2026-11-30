"""Check DTGAP line metrology and which tip has closed."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from measure_dtgap import measure_dtgap


class DoubleGapMeasurements(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((512, 512), dtype=bool)
        self.mask[22:490, 300:320] = True
        self.mask[145:175, :260] = True
        self.mask[290:323, :280] = True

    def test_distinct_gaps_and_width(self):
        record = measure_dtgap(self.mask, 2.0)
        self.assertEqual(record["width_nm"], 40.0)
        self.assertEqual(record["gap_upper_nm"], 80.0)
        self.assertEqual(record["gap_lower_nm"], 40.0)
        self.assertEqual(record["gap_mean_nm"], 60.0)

    def test_upper_bridge_does_not_close_lower_gap(self):
        self.mask[146:148, 260:301] = True
        record = measure_dtgap(self.mask, 2.0)
        self.assertEqual(record["gap_upper_status"], "connected")
        self.assertEqual(record["gap_upper_nm"], 0.0)
        self.assertEqual(record["gap_lower_status"], "open")
        self.assertEqual(record["gap_lower_nm"], 40.0)
        self.assertIsNone(record["gap_mean_nm"])

    def test_missing_tip_keeps_vertical_measurement(self):
        self.mask[145:175, :260] = False
        record = measure_dtgap(self.mask, 2.0)
        self.assertEqual(record["width_nm"], 40.0)
        self.assertIsNone(record["gap_upper_nm"])
        self.assertIsNone(record["gap_lower_nm"])

    def test_broad_foreground_is_not_an_isolated_vertical_trace(self):
        mask = np.zeros((512, 512), dtype=bool)
        mask[30:430, 256:470] = True
        record = measure_dtgap(mask, 2.0)
        self.assertIsNone(record["width_nm"])
        self.assertEqual(record["width_candidate_nm"], 428.0)
        self.assertEqual(record["width_status"], "vertical foreground too broad")

    def test_left_edge_debris_is_not_counted_as_a_horizontal_arm(self):
        self.mask[290:323, 25:280] = False
        record = measure_dtgap(self.mask, 2.0)
        self.assertEqual(record["n_horizontal_bands"], 2)
        self.assertEqual(record["n_supported_bands"], 1)
        self.assertIsNone(record["gap_lower_nm"])
