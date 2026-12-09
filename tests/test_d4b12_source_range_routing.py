import unittest
import xml.etree.ElementTree as ET
import numpy as np
from lab import d4b12_source_range_routing as b

class RoutingTests(unittest.TestCase):
    def fixture(self):
        src=ET.fromstring('<root><WrapCylinder name="w"><quadrant>-y</quadrant></WrapCylinder><Millard2012EquilibriumMuscle name="m"><GeometryPath><PathPoint/><PathPoint/><PathPoint/><PathWrap><wrap_object>w</wrap_object><range>1 3</range></PathWrap></GeometryPath></Millard2012EquilibriumMuscle></root>')
        root=ET.fromstring('<mujoco><worldbody><body><geom name="w_cylinder"/><site name="w_cylinder_sidesite"/></body></worldbody><tendon><spatial name="m_tendon"><site site="a"/><geom geom="w_cylinder"/><site site="b"/><site site="c"/></spatial></tendon></mujoco>')
        return src,root
    def test_range(self):
        self.assertEqual(b.allowed_gaps("-1 -1",5),[1,2,3,4])
        self.assertEqual(b.allowed_gaps("2 4",5),[2,3])
        with self.assertRaises(ValueError): b.allowed_gaps("2 7",5)
    def test_candidate_range_and_default_side(self):
        src,root=self.fixture()
        baseline,options,reason=b.candidate_specs(src,root,"m")
        self.assertEqual(baseline,(1,None))
        self.assertEqual(set(options),{(2,None),(1,"w_cylinder_sidesite"),(2,"w_cylinder_sidesite")})
        self.assertEqual(reason,"eligible")
    def test_apply_preserves_sites_and_object(self):
        src,root=self.fixture()
        b.apply_spec(root,"m",(2,"w_cylinder_sidesite"))
        route=b.named_route(root,"m")
        self.assertEqual([x.get("site") for x in route.findall("site")],["a","b","c"])
        self.assertEqual(list(route)[2].get("geom"),"w_cylinder")
        self.assertEqual(list(route)[2].get("sidesite"),"w_cylinder_sidesite")
    def test_multi_wrap_skipped(self):
        src,root=self.fixture()
        src.find(".//GeometryPath").append(ET.Element("PathWrap"))
        self.assertEqual(b.candidate_specs(src,root,"m")[2],"multi_or_missing_wrap")
    def test_original_range_restricted(self):
        src,root=self.fixture()
        src.find(".//range").text="2 3"
        self.assertTrue(all(x[0]==2 for x in b.candidate_specs(src,root,"m")[1]))
    def test_score_accepts_only_arm_gain_and_length_guard(self):
        self.assertTrue(b.accept_score((1.,.01),(2.,.01),(2.,.01)))
        self.assertFalse(b.accept_score((1.,.02),(2.,.01),(2.,.01)))
        self.assertFalse(b.accept_score((2.,.009),(2.,.01),(2.,.01)))
    def test_weighted_score(self):
        l=np.array([[1.,1.],[2.,2.]])
        a=np.array([[0.,.1],[0.,.2]])
        self.assertAlmostEqual(b.score(l,a,np.array([2.,3.]))[0],.8)
    def test_qualification_requires_bilateral_and_no_collateral(self):
        joints={k:{"actual_net_baseline_rms_Nm":10.,"actual_net_ablation_rms_Nm":5.} for k in ("knee_angle_l","knee_angle_r","hip_flexion_l","hip_flexion_r")}
        result={"by_joint":joints,"bilateral_selected_reduction_at_least_half":True}
        self.assertTrue(b.qualify(result,1,True))
        self.assertFalse(b.qualify(result,0,True))
        joints["hip_flexion_l"]["actual_net_ablation_rms_Nm"]=13.
        self.assertFalse(b.qualify(result,1,True))
if __name__=="__main__": unittest.main()
