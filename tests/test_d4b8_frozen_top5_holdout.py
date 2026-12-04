"""D4B8 source-free frozen-selection, no-data-leak, counterfactual controls."""
from __future__ import annotations

import math
from pathlib import Path
import unittest

import numpy as np
from lab import d4b8_frozen_top5_holdout as m
from lab import d4b4_static_joint_moments as b4


def sample(nposes=4):
    sf=np.full((4,nposes,80),100.,dtype=float)
    nf=np.full_like(sf,100.)
    rs=np.zeros((nposes,80,4),dtype=float)
    rm=np.zeros_like(rs)
    return sf,nf,rs,rm


def fixed():
    return {"knee_angle_r":np.arange(5,dtype=int),
            "knee_angle_l":np.arange(10,15,dtype=int)}


class D4B8HoldoutContractTests(unittest.TestCase):

    def test_grid_is_twelve_new_poses_none_overlaps_selection(self):
        rows=m.validate_heldout_pose_grid()
        self.assertEqual(len(rows),3)
        seen={(kr,kl,hr,hl)
              for knees,hips in rows
              for (kr,kl),(hr,hl) in zip(knees,hips)}
        self.assertEqual(len(seen),12)
        self.assertEqual(m.TOP_K,5)
        self.assertEqual(m.HYPOTHESIS_FRACTION,.80)

    def test_train_ranking_selected_only_on_original_two_pose_tensors(self):
        sf,nf,rs,rm=sample(2)
        for k in range(5):
            rm[:,k,b4.COORDINATES.index("knee_angle_r")]=.1-.01*k
        for k in range(10,15):
            rm[:,k,b4.COORDINATES.index("knee_angle_l")]=.2-.01*(k-10)
        ranking=m.fixed_top5_from_training(sf,nf,rs,rm)
        self.assertEqual(ranking["knee_angle_r"].tolist(),[0,1,2,3,4])
        self.assertEqual(ranking["knee_angle_l"].tolist(),[10,11,12,13,14])

    def test_train_ties_stably_follow_original_index_order(self):
        sf,nf,rs,rm=sample(2)
        rm[:,:,:]=.01
        result=m.fixed_top5_from_training(sf,nf,rs,rm)
        self.assertEqual(result["knee_angle_r"].tolist(),[0,1,2,3,4])

    def test_training_rejects_bad_shape_or_nonfinite(self):
        sf,nf,rs,rm=sample(2)
        nf[0,0,0]=math.nan
        with self.assertRaises(ValueError):
            m.fixed_top5_from_training(sf,nf,rs,rm)
        sf,nf,rs,rm=sample(4)
        with self.assertRaises(ValueError):
            m.fixed_top5_from_training(sf,nf,rs,rm)

    def test_all_holdout_error_from_fixed_five_eliminated_algebraically(self):
        sf,nf,rs,rm=sample()
        rm[:,0:5,b4.COORDINATES.index("knee_angle_r")]=.1
        rm[:,10:15,b4.COORDINATES.index("knee_angle_l")]=.2
        out=m.holdout_metrics(sf,nf,rs,rm,fixed(),"test")
        for knee in m.D4B7_REFERENCE:
            row=out[knee]
            self.assertAlmostEqual(row["fixed_training_top5_share_of_absolute_geometry_error"],1.)
            self.assertEqual(row["frozen_five_arm_replacement_residual_rms_Nm"],0.)
            self.assertEqual(row["frozen_five_replacement_reduction_pct"],100.)

    def test_holdout_error_in_different_five_not_magically_corrected(self):
        sf,nf,rs,rm=sample()
        rm[:,30:35,b4.COORDINATES.index("knee_angle_r")]=.1
        rm[:,40:45,b4.COORDINATES.index("knee_angle_l")]=.2
        out=m.holdout_metrics(sf,nf,rs,rm,fixed(),"test")
        for row in out.values():
            self.assertEqual(row["fixed_training_top5_share_of_absolute_geometry_error"],0.)
            self.assertEqual(row["frozen_five_replacement_reduction_pct"],0.)
            self.assertEqual(row["training_top5_overlap_with_evaluation_top5_diagnostic"],0)

    def test_signed_cancellation_cannot_fake_high_contribution_share(self):
        sf,nf,rs,rm=sample()
        rm[:,0,b4.COORDINATES.index("knee_angle_r")]=.1
        rm[:,5,b4.COORDINATES.index("knee_angle_r")]=-.1
        rm[:,10,b4.COORDINATES.index("knee_angle_l")]=.1
        rm[:,15,b4.COORDINATES.index("knee_angle_l")]=-.1
        out=m.holdout_metrics(sf,nf,rs,rm,fixed(),"test")
        for row in out.values():
            self.assertAlmostEqual(row["fixed_training_top5_share_of_absolute_geometry_error"],.5)
            self.assertEqual(row["original_native_total_net_error_rms_Nm"],0.)
            self.assertEqual(row["frozen_five_arm_replacement_residual_rms_Nm"],10.)
            self.assertIsNone(row["frozen_five_replacement_reduction_pct"])

    def test_invalid_frozen_selection_rejected(self):
        sf,nf,rs,rm=sample()
        rm[:,:,:]=.1
        invalid=fixed()
        invalid["knee_angle_r"]=np.array([0,0,1,2,3])
        with self.assertRaises(ValueError):
            m.holdout_metrics(sf,nf,rs,rm,invalid,"test")

    def test_all_80_muscles_and_finite_values_required(self):
        sf,nf,rs,rm=sample()
        rm[:,:,:]=.01
        bad=sf[:,:,:79]
        with self.assertRaises(ValueError):
            m.holdout_metrics(bad,nf,rs,rm,fixed(),"test")
        rm[0,79,2]=math.nan
        with self.assertRaises(ValueError):
            m.holdout_metrics(sf,nf,rs,rm,fixed(),"test")

    def test_reference_replay_gate_accepts_exact_prior(self):
        ref={"status":"ATTRIBUTION_VALID_MEASURED","poses":2,
             "joint_moments":{"a1":{}}}
        report={}
        for knee,x in m.D4B7_REFERENCE.items():
            ref["joint_moments"]["a1"][knee]={"net_error_rms_Nm":x["selection_total_rms_Nm"]}
            report[knee]={"5":{"absolute_share":x["selection_top5_share"],
                                "counterfactual_net_rms_Nm":x["selection_counterfactual_rms_Nm"]}}
        self.assertTrue(m.frozen_reference_validation(ref,fixed(),report))
        report["knee_angle_r"]["5"]["absolute_share"]-=.01
        with self.assertRaises(ValueError):
            m.frozen_reference_validation(ref,fixed(),report)

    def test_protocol_freezes_selection_and_distinguishes_holdout(self):
        p=(Path(__file__).resolve().parents[1]/"lab"/
           "D4B8_FROZEN_TOP5_HOLDOUT_PROTOCOL_2026-12-03.md").read_text()
        self.assertIn("before the first D4B8 original-source execution",p)
        self.assertIn("NOT claimed held out from the converter",p)
        self.assertIn("not a fitted correction",p.lower())
        self.assertIn("≥80%",p)


if __name__=="__main__":
    unittest.main()
