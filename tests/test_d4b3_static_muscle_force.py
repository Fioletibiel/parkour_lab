"""Source-free, negative-control D4B3 static force scoring tests."""
import math
from pathlib import Path
import unittest
import numpy as np
from lab import d4b3_static_muscle_force as m


def fixture(p=4):
    shape=(4,p,80)
    src=np.full(shape,100.,dtype=float)
    nat=np.full(shape,105.,dtype=float)
    fmax=np.full(80,1000.,dtype=float)
    valid=np.ones(shape,dtype=bool)
    fib=np.full(shape,100.,dtype=float)
    clamped=np.zeros(shape,dtype=bool)
    return [src,nat,fmax,valid,fib,clamped,0]


class D4B3ForcesContract(unittest.TestCase):
    def test_correct_full_nominal_coverage(self):
        r=m.summarize_forces(*fixture(),cohort="core")
        self.assertEqual(r["classification"],"FORCE_SCREEN_VALID_MEASURED")
        self.assertEqual(r["expected_original_force_samples"],1280)
        self.assertEqual(r["usable_source_native_force_samples"],1280)
        self.assertEqual(r["errors_pct_original_individual_fmax"]["a1"]["rms_pct_fmax"],.5)
        self.assertEqual(r["absolute_muscle_force_accuracy_pass"],"NOT_ESTABLISHED")

    def test_two_high_flexion_poses(self):
        r=m.summarize_forces(*fixture(p=2),cohort="2023_only")
        self.assertEqual(r["expected_original_force_samples"],640)
        self.assertEqual(r["classification"],"FORCE_SCREEN_VALID_MEASURED")

    def test_missing_one_muscle_is_invalid(self):
        f=fixture()
        f[0]=f[0][:,:,:79]
        with self.assertRaises(ValueError):
            m.summarize_forces(*f,cohort="core")

    def test_no_equilibrium_is_reported_nonpass(self):
        f=fixture()
        f[3][:,:,0]=False
        r=m.summarize_forces(*f,cohort="core")
        self.assertEqual(r["classification"],"SOURCE_EQUILIBRIUM_COVERAGE_FAIL")
        self.assertEqual(r["minimum_per_muscle_activation_usable_fraction"],0.)
        self.assertEqual(r["errors_pct_original_individual_fmax"]["a1"]["usable_muscles"],79)

    def test_native_infinite_force_rejected_even_when_unscored(self):
        f=fixture()
        f[1][0,0,0]=math.inf
        f[3][0,0,0]=False
        with self.assertRaises(ValueError):
            m.summarize_forces(*f,cohort="core")

    def test_nonfinite_usable_source_rejected(self):
        f=fixture()
        f[0][0,0,0]=np.nan
        with self.assertRaises(ValueError):
            m.summarize_forces(*f,cohort="core")

    def test_tendon_fiber_inequilibrium_is_fatal_if_marked_usable(self):
        f=fixture()
        f[4][0,0,0]=102.
        with self.assertRaises(ValueError):
            m.summarize_forces(*f,cohort="core")

    def test_invalid_fmax_rejected(self):
        f=fixture()
        f[2][8]=0.
        with self.assertRaises(ValueError):
            m.summarize_forces(*f,cohort="core")

    def test_no_arbitrary_force_accuracy_pass(self):
        f=fixture()
        f[1][:]=90000.
        r=m.summarize_forces(*f,cohort="core")
        self.assertGreater(r["errors_pct_original_individual_fmax"]["a1"]["rms_pct_fmax"],100.)
        self.assertEqual(r["absolute_muscle_force_accuracy_pass"],"NOT_ESTABLISHED")

    def test_frozen_original_poses_and_activations(self):
        from lab import d4b1_open_model_native as p0
        self.assertEqual(m.ACTIVATIONS,(0.,.25,.5,1.))
        self.assertEqual(len(p0.CORE_KNEES),4)
        self.assertEqual(len(p0.EXTRA_KNEES),2)
        self.assertEqual(m.EXPECTED_MUSCLES,80)
        protocol=(Path(__file__).resolve().parents[1]/"lab"/
                  "D4B3_STATIC_MUSCLE_FORCE_PROTOCOL_2026-11-28.md").read_text()
        self.assertIn("before first force computation",protocol)
        self.assertIn("99%",protocol)
        self.assertIn("no",protocol.lower())


if __name__=="__main__":
    unittest.main()
