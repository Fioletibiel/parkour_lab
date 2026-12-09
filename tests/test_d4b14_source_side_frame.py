import unittest
import xml.etree.ElementTree as ET
import numpy as np
from lab import d4b14_source_side_frame as b

class SideFrameTests(unittest.TestCase):
    def test_signed_selector(self):
        np.testing.assert_allclose(b.selector("-x",.03),[-.031,0,0])
        np.testing.assert_allclose(b.selector("+z",.03,.05),[0,0,.051])
        np.testing.assert_allclose(b.selector("-z",.03,.05),[0,0,-.051])
        with self.assertRaises(b.Blocked): b.selector("all",.03)
    def test_local_gate(self):
        p=np.zeros(3);r=np.eye(3);s=np.array([.02,.04])
        b.local_geometry_gate(p,r,s,p,r,s)
        with self.assertRaisesRegex(b.Blocked,"size_mismatch"):
            b.local_geometry_gate(p,r,s,p,r,s+.001)
        with self.assertRaisesRegex(b.Blocked,"local_center_mismatch"):
            b.local_geometry_gate(p,r,s,p+.001,r,s)
        with self.assertRaisesRegex(b.Blocked,"local_orientation_mismatch"):
            b.local_geometry_gate(p,r,s,p,np.diag([-1,-1,1]),s)
    def test_ground_gate(self):
        p=np.zeros(3);r=np.eye(3)
        b.ground_geometry_gate(p,r,p+.0001,r)
        with self.assertRaisesRegex(b.Blocked,"ground_center_mismatch"):
            b.ground_geometry_gate(p,r,p+.01,r)
        with self.assertRaisesRegex(b.Blocked,"ground_orientation_mismatch"):
            b.ground_geometry_gate(p,r,p,np.diag([-1,-1,1]))
    def test_owner(self):
        root=ET.fromstring('<root><Body name="f"><WrapObjectSet><objects><WrapCylinder name="w"/></objects></WrapObjectSet></Body></root>')
        self.assertEqual(b.owner(root,root.find(".//WrapCylinder")),"f")
        root=ET.fromstring('<root><Body name="f"><PhysicalOffsetFrame><WrapCylinder/></PhysicalOffsetFrame></Body></root>')
        with self.assertRaisesRegex(b.Blocked,"unsupported_source_offset_frame"):
            b.owner(root,root.find(".//WrapCylinder"))
    def test_d4b13_replay(self):
        counts={"residual_routes":4,"complete_routes":2,"lossy_routes":0,"candidate_attempts":8,"invalid_candidates":0,"complete_edits":2,"lossy_edits":0}
        r={"counts":counts,"unsupported":{"missing_side_mapping":2},"qualified":False,
           "incremental":{"by_joint":{k:{"actual_net_ablation_rms_Nm":35.169,"selected_reduction_fraction":.447278} for k in b.b10.KNEES}}}
        b.replay_gate(r)
        r["qualified"]=True
        with self.assertRaises(ValueError): b.replay_gate(r)
    def test_qualification(self):
        cumulative={"bilateral_selected_reduction_at_least_half":True}
        incremental={"by_joint":{k:{"selected_reduction_fraction":.05,"actual_net_ablation_rms_Nm":9.,"actual_net_baseline_rms_Nm":10.} for k in ("knee_angle_l","knee_angle_r","hip_flexion_l","hip_flexion_r")}}
        self.assertTrue(b.qualify(cumulative,incremental,1,True))
        self.assertFalse(b.qualify(cumulative,incremental,0,True))
        self.assertFalse(b.qualify(cumulative,incremental,1,False))
        cumulative["bilateral_selected_reduction_at_least_half"]=False
        self.assertFalse(b.qualify(cumulative,incremental,1,True))
        cumulative["bilateral_selected_reduction_at_least_half"]=True
        incremental["by_joint"]["knee_angle_l"]["selected_reduction_fraction"]=0.
        self.assertFalse(b.qualify(cumulative,incremental,1,True))

if __name__=="__main__": unittest.main()
