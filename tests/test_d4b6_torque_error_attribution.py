"""D4B6 source-free algebra and failure controls, no anatomical assets."""
from __future__ import annotations

import inspect
from pathlib import Path
import unittest

import numpy as np
from lab import d4b4_static_joint_moments as b4
from lab import d4b6_torque_error_attribution as a


def fixture(p=4):
    sf=np.full((4,p,80),100.,dtype=float)
    nf=sf.copy()
    rs=np.full((p,80,4),.01,dtype=float)
    rm=rs.copy()
    return [sf,nf,rs,rm,rs.copy(),rm.copy()]


class D4B6AttributionContract(unittest.TestCase):
    def test_exact_zero_error(self):
        r=a.summarize_attribution(*fixture(),cohort="core")
        self.assertEqual(r["status"],a.STATUS)
        self.assertEqual(r["force_geometry_identity_max_abs_residual_Nm"],0.)
        j=r["attribution"]["a1"]["knee_angle_r"]
        self.assertEqual(j["total_error"]["rms_Nm"],0.)
        self.assertEqual(j["force_only_error"]["rms_Nm"],0.)
        self.assertEqual(j["geometry_only_error"]["rms_Nm"],0.)
        self.assertEqual(r["joint_torque_accuracy_pass"],"NOT_ESTABLISHED")

    def test_force_only(self):
        f=fixture()
        f[1][:,:,:]=120.
        r=a.summarize_attribution(*f,cohort="core")
        j=r["attribution"]["a1"]["hip_flexion_l"]
        self.assertEqual(j["force_only_error"]["rms_Nm"],16.)
        self.assertEqual(j["geometry_only_error"]["rms_Nm"],0.)
        self.assertEqual(j["total_error"]["rms_Nm"],16.)

    def test_geometry_only(self):
        f=fixture()
        f[3][:,:,:]=.015
        f[5]=f[3].copy()
        r=a.summarize_attribution(*f,cohort="core")
        j=r["attribution"]["a1"]["knee_angle_l"]
        self.assertEqual(j["force_only_error"]["rms_Nm"],0.)
        self.assertEqual(j["geometry_only_error"]["rms_Nm"],40.)
        self.assertEqual(j["total_error"]["rms_Nm"],40.)
        self.assertEqual(j["geometry_rms_magnitude_ratio_not_variance_share"],1.)

    def test_opposing_force_and_geometry_cancel_net(self):
        f=fixture()
        f[0][:,:,:]=0
        f[1][:,:,:]=0
        for vec in (f[2],f[3]):
            vec[:,:,:]=0
        f[0][:,:,0]=100.
        f[1][:,:,0]=200.
        f[2][:,0,0]=.1
        f[3][:,0,0]=.05
        f[4]=f[2].copy()
        f[5]=f[3].copy()
        r=a.summarize_attribution(*f,cohort="core")
        j=r["attribution"]["a1"]["knee_angle_r"]
        self.assertEqual(j["total_error"]["rms_Nm"],0.)
        self.assertEqual(j["force_only_error"]["rms_Nm"],10.)
        self.assertEqual(j["geometry_only_error"]["rms_Nm"],10.)
        self.assertEqual(j["sum_abs_force_contribution_error_mean_Nm"],10.)
        self.assertEqual(j["sum_abs_geometry_contribution_error_mean_Nm"],10.)
        self.assertEqual(j["geometry_rms_magnitude_ratio_not_variance_share"],.5)
        self.assertEqual(r["force_geometry_decomposition_proven"],True)

    def test_nan_input_rejected(self):
        f=fixture()
        f[3][0,0,0]=np.nan
        with self.assertRaises(ValueError):
            a.summarize_attribution(*f,cohort="core")

    def test_fd_mismatch_rejected(self):
        f=fixture()
        f[4][:,:,:]+=2e-6
        with self.assertRaises(ValueError):
            a.summarize_attribution(*f,cohort="core")

    def test_coverage_mismatch_rejected(self):
        f=fixture()
        f[1]=f[1][:,:,:79]
        with self.assertRaises(ValueError):
            a.summarize_attribution(*f,cohort="core")

    def test_d4b4_backward_compatible_summarizer(self):
        signature=inspect.signature(b4.measure_cohort)
        self.assertIn("summarizer",signature.parameters)
        self.assertIsNone(signature.parameters["summarizer"].default)
        r=b4.summarize_torque(*fixture(),cohort="core")
        self.assertEqual(r["status"],b4.STATUS)
        self.assertNotIn("attribution",r)

    def test_frozen_baselines_and_validity_protocol(self):
        self.assertEqual(a.BASELINE_REPLAY_TOL_NM,.25)
        self.assertEqual(a.IDENTITY_RESIDUAL_TOL_NM,1e-8)
        self.assertAlmostEqual(a.PRIOR_D4B4_KNEE_RMS["2023_only"]["knee_angle_r"],129.4938188)
        self.assertAlmostEqual(a.PRIOR_D4B4_KNEE_RMS["2023_only"]["knee_angle_l"],130.0104343)
        p=(Path(__file__).resolve().parents[1]/"lab"/
           "D4B6_TORQUE_ERROR_ATTRIBUTION_PROTOCOL_2026-11-29.md").read_text()
        self.assertIn("Frozen before first D4B6 original-source native CI",p)
        self.assertIn("opposing signed components may cancel",p)
        self.assertIn("No hardware sizing",p)

    def test_prior_baseline_replay_rejection(self):
        def row(value,cohort):
            return {"status":a.STATUS,
                    "joint_moments":{"a1":{
                        "knee_angle_r":{"net_error_rms_Nm":value},
                        "knee_angle_l":{"net_error_rms_Nm":value}}},
                    "cohort":cohort}
        r={"core":row(0.,"core"),"beyond_120deg":row(0.,"2023_only")}
        with self.assertRaises(ValueError):
            a.replay_prior_b4(r)

if __name__=="__main__":
    unittest.main()
