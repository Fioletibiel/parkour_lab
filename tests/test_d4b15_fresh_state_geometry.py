"""Synthetic-only tests for the fresh-state screen."""
import unittest
import numpy as np
from lab import d4b15_fresh_state_geometry as exp

class FreshStateTests(unittest.TestCase):
    def test_frozen_inputs(self):
        p=exp.fresh_poses({"unscored":0.1})
        exp.check_novel(p,[])
        self.assertEqual(len(p),21)
        np.testing.assert_allclose([p[0][k] for k in exp.COORDS],exp.START)
        np.testing.assert_allclose([p[-1][k] for k in exp.COORDS],exp.END)
        self.assertTrue(all(x["unscored"]==0.1 for x in p))

    def test_overlap_fails(self):
        p=exp.fresh_poses({})
        with self.assertRaisesRegex(ValueError,"POSE_OVERLAP"):
            exp.check_novel(p,[p[9]])

    def test_metric_strict_threshold_and_distinct_pairs(self):
        a=np.array([[.005,.006],[.0,-.007]])
        v=exp.metric(a)
        self.assertEqual(v["samples_over_5mm"],2)
        self.assertEqual(v["distinct_pairs_over_5mm"],1)
        self.assertAlmostEqual(v["max_abs_mm"],7.)
        self.assertAlmostEqual(v["rms_mm"],np.sqrt((25+36+49)/4))

    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError):
            exp.metric([np.nan])

    def test_screen_classes_and_increment(self):
        l=np.zeros((2,21,80))
        a=np.zeros((2,21,80,4))
        g={"unresolved_two":[0,1],"other_selected":list(range(2,10)),
           "remaining":list(range(10,80))}
        self.assertEqual(exp.summarize(l,a,g)["screen_class"],"NO_SCREEN_EXCEEDANCE")
        l[1,3,0]=.006
        self.assertEqual(exp.summarize(l,a,g)["screen_class"],"RESIDUAL_TWO_ONLY")
        a[1,3,10,1]=.006
        s=exp.summarize(l,a,g)
        self.assertEqual(s["screen_class"],"BROAD_GEOMETRY_DISCREPANCY")
        self.assertEqual(s["groups"]["remaining"]["arm_increment_error"]["samples_over_5mm"],2)

if __name__=="__main__":
    unittest.main()
