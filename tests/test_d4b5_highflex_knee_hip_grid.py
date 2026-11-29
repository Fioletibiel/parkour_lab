"""Source-free frozen-grid and source/native comparison contract tests."""
from __future__ import annotations

import math
from pathlib import Path
import unittest

from lab import d4b5_highflex_knee_hip_grid as g


def example(value, cohort="highflex_grid"):
    keys = ("path_length_rms_mm_overall", "path_length_rms_mm_median_muscle",
            "path_length_rms_mm_p95_muscle", "path_length_rms_mm_worst_muscle",
            "path_length_abs_max_mm", "moment_arm_rms_mm_mean_scored_pair",
            "moment_arm_rms_mm_median_scored_pair",
            "moment_arm_rms_mm_worst_scored_pair",
            "moment_arm_rms_pct_source_peak_mean")
    return dict({x: float(value) for x in keys},
                **{"classification": "SCREEN_VALID_MEASURED",
                   "cohort": cohort, "source_native_lengths_compared": 320,
                   "scored_pairs_above_1mm_source_peak": 76})


class D4B5ScientificGridTests(unittest.TestCase):
    def test_fixed_three_by_four_grid(self):
        rows = g.symmetric_grid()
        self.assertEqual(len(rows), 3)
        for i, (knees, hips) in enumerate(rows):
            self.assertEqual(len(knees), 4)
            self.assertEqual(len(hips), 4)
            self.assertEqual(tuple(a for a, _ in knees), g.KNEE_GRID)
            self.assertTrue(all(a == b for a, b in knees))
            self.assertTrue(all(a == b == g.HIP_GRID[i] for a, b in hips))

    def test_independent_2023_knee_and_hip_limits(self):
        self.assertGreater(g.KNEE_GRID[0], 0.)
        self.assertLess(g.KNEE_GRID[-1], 2.4434609527920599)
        self.assertLess(g.HIP_GRID[-1], 2.0943951)
        self.assertTrue(sum(1 for k in g.KNEE_GRID if k > 2.0943951) == 3)

    def test_first_measurement_before_last_highflex(self):
        self.assertLess(g.KNEE_GRID[0], 2.0943951)
        self.assertGreater(g.KNEE_GRID[-1], 2.3)

    def test_delta_preserves_negative_improvement(self):
        r=g.compare_rows(example(10), example(3), 0)
        self.assertEqual(r["error_change_mm_or_pct_stage2_minus_stage1"]
                         ["path_length_abs_max_mm"], -7.)
        self.assertEqual(r["muscle_accuracy_pass"], "NOT_ESTABLISHED")

    def test_delta_does_not_hide_worsening(self):
        r=g.compare_rows(example(1), example(20), 2)
        self.assertFalse(r["max_path_length_error_improved"])
        self.assertEqual(r["hip_rad"], g.HIP_GRID[2])

    def test_invalid_cohort_rejected(self):
        bad=example(10)
        bad["classification"]="SCREEN_INVALID_FD"
        with self.assertRaises(ValueError):
            g.compare_rows(bad,example(4),1)

    def test_frozen_two_pose_baseline_values(self):
        self.assertEqual(g.BASELINE_TOLERANCE_MM, .01)
        self.assertAlmostEqual(g.BASELINE_STAGE1_EXTENSION_ERROR_MM, 9.44103028)
        self.assertAlmostEqual(g.BASELINE_STAGE2_EXTENSION_ERROR_MM, 9.44102371)

    def test_protocol_is_explicit_about_synthetic_nonclinical_grid(self):
        root=Path(__file__).resolve().parents[1]
        protocol=(root/"lab"/"D4B5_KNEE_HIP_HIGHFLEX_GRID_PROTOCOL_2026-11-29.md").read_text()
        self.assertIn("before first D4B5 original-source CI run", protocol)
        self.assertIn("12 *new* bilateral-symmetric", protocol)
        self.assertIn("No private Parkour/patient inputs",protocol)
        self.assertIn("not an actual chair seat-off", protocol)

if __name__=="__main__":
    unittest.main()
