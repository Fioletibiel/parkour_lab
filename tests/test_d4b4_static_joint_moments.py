"""D4B4 source-free accuracy, mutation, and cancellation-resistance tests."""
import math
import unittest
import numpy as np
from lab import d4b4_static_joint_moments as m


def fixture(p=4):
    forces=np.full((4,p,80),100.,dtype=float)
    reference_arms=np.zeros((p,80,4),dtype=float)
    reference_arms[:,:,0]=.01
    native_forces=forces.copy()
    native_arms=reference_arms.copy()
    return [forces,native_forces,reference_arms,native_arms,
            reference_arms.copy(),native_arms.copy()]


class TorqueScreenTests(unittest.TestCase):
    def test_nominal_full_coverage(self):
        r=m.summarize_torque(*fixture(),cohort="core")
        self.assertEqual(r["status"],"TORQUE_SCREEN_VALID_MEASURED")
        self.assertEqual(r["source_native_joint_moment_cells"],64)
        self.assertEqual(r["total_muscle_joint_moment_contributions_per_engine"],5120)
        self.assertEqual(r["joint_moments"]["a1"]["knee_angle_r"]["net_error_rms_Nm"],0.)
        self.assertEqual(r["absolute_joint_torque_accuracy_pass"],"NOT_ESTABLISHED")

    def test_high_flexion_two_states(self):
        r=m.summarize_torque(*fixture(2),cohort="2023_only")
        self.assertEqual(r["source_native_joint_moment_cells"],32)
        self.assertEqual(r["total_muscle_joint_moment_contributions_per_engine"],2560)

    def test_signed_cancellation_cannot_hide_error(self):
        xs=fixture()
        for v in (xs[2],xs[3]):
            v[:,:,:]=0
        xs[2][:,0,0]=.01
        xs[2][:,1,0]=-.01
        xs[3][:,0,0]=.015
        xs[3][:,1,0]=-.015
        xs[4]=xs[2].copy()
        xs[5]=xs[3].copy()
        r=m.summarize_torque(*xs,cohort="core")
        knee=r["joint_moments"]["a1"]["knee_angle_r"]
        self.assertEqual(knee["net_error_rms_Nm"],0.)
        self.assertEqual(knee["absolute_contribution_error_mean_Nm"],1.)

    def test_large_error_not_termed_accuracy_pass(self):
        xs=fixture()
        xs[3][:,:,:]=-.09
        xs[5]=xs[3].copy()
        r=m.summarize_torque(*xs,cohort="core")
        self.assertGreater(r["joint_moments"]["a1"]["knee_angle_r"]["net_error_rms_Nm"],100.)
        self.assertEqual(r["absolute_joint_torque_accuracy_pass"],"NOT_ESTABLISHED")

    def test_sign_flip_when_source_magnitude_at_least_5nm(self):
        xs=fixture()
        for v in (xs[2],xs[3]):
            v[:,:,:]=0
        xs[2][:,0,0]=.1
        xs[3][:,0,0]=-.1
        xs[4]=xs[2].copy()
        xs[5]=xs[3].copy()
        r=m.summarize_torque(*xs,cohort="core")
        knee=r["joint_moments"]["a1"]["knee_angle_r"]
        self.assertEqual(knee["source_moment_sign_flips_above_5Nm"],4)

    def test_nan_perturbed_arm_rejected(self):
        for index in (2,3,4,5):
            xs=fixture()
            xs[index][0,0,0]=math.nan
            with self.subTest(index=index),self.assertRaises(ValueError):
                m.summarize_torque(*xs,cohort="core")

    def test_nan_force_rejected_even_without_arm(self):
        for index in (0,1):
            xs=fixture()
            xs[index][0,0,79]=math.inf
            with self.subTest(index=index),self.assertRaises(ValueError):
                m.summarize_torque(*xs,cohort="core")

    def test_missing_muscle_or_joint_coordinate_rejected(self):
        xs=fixture()
        xs[0]=xs[0][:,:,:79]
        with self.assertRaises(ValueError):
            m.summarize_torque(*xs,cohort="core")
        xs=fixture()
        xs[3]=xs[3][:,:,:3]
        with self.assertRaises(ValueError):
            m.summarize_torque(*xs,cohort="core")

    def test_negative_muscle_tension_rejected(self):
        xs=fixture()
        xs[1][0,0,0]=-1
        with self.assertRaises(ValueError):
            m.summarize_torque(*xs,cohort="core")

    def test_fd_inconsistent_is_invalid_not_pass(self):
        xs=fixture()
        xs[4][:,:,:]+=2e-6
        r=m.summarize_torque(*xs,cohort="core")
        self.assertEqual(r["status"],"TORQUE_SCREEN_INVALID_FD")
        self.assertLess(r["original_fd_h_vs_10h_consistency_fraction"],.99)

    def test_fixed_frozen_pose_activation_protocol(self):
        from lab import d4b1_open_model_native as p0
        self.assertEqual(len(p0.CORE_KNEES),4)
        self.assertEqual(len(p0.EXTRA_KNEES),2)
        self.assertEqual(m.ACTIVATIONS,(0.,.25,.5,1.))
        self.assertEqual(m.COORDINATES,("knee_angle_r","knee_angle_l",
                                        "hip_flexion_r","hip_flexion_l"))
        self.assertEqual(m.SIGN_FLIP_SOURCE_THRESHOLD_NM,5.)
        self.assertEqual(m.FD_TOL_M,1e-6)


if __name__=="__main__":
    unittest.main()
