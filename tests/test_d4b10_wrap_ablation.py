import unittest
import xml.etree.ElementTree as ET
import numpy as np
from lab import d4b10_wrap_ablation as b
from lab import d4b4_static_joint_moments as b4

class AblationTests(unittest.TestCase):
    def test_only_selected_geom_removed(self):
        tree=ET.ElementTree(ET.fromstring('<mujoco><tendon><spatial name="a"><site site="a"/><geom geom="g" sidesite="s"/><site site="b"/></spatial><spatial name="b"><site site="c"/><geom geom="h"/><site site="d"/></spatial></tendon></mujoco>'))
        self.assertEqual(b.remove_wraps(tree,["a"]),1)
        routes=tree.getroot().findall("./tendon/spatial")
        self.assertEqual([x.get("site") for x in routes[0]],["a","b"])
        self.assertEqual(len(routes[1].findall("geom")),1)
    def test_missing_route_rejected(self):
        with self.assertRaises(ValueError):
            b.remove_wraps(ET.ElementTree(ET.fromstring("<mujoco/>")),["a"])
    def fixture(self):
        f=np.ones((4,12,80)); a=np.zeros((12,80,4)); m=a.copy()
        ids={b.KNEES[0]:list(range(5)),b.KNEES[1]:list(range(5,10))}
        for k in b.KNEES:
            m[:,ids[k],b4.COORDINATES.index(k)]=1
        return (f,f,a,m),(f,f,a,a.copy()),ids
    def test_fixed_force_reduction(self):
        base,variant,ids=self.fixture()
        self.assertTrue(b.compare(base,variant,ids)["bilateral_selected_reduction_at_least_half"])
    def test_collateral_rejected(self):
        base,variant,ids=self.fixture()
        variant[3][:,20,0]=.01
        with self.assertRaises(ValueError): b.compare(base,variant,ids)
    def test_source_change_rejected(self):
        base,variant,ids=self.fixture()
        variant=list(variant);variant[2]=variant[2].copy();variant[2][:,0,0]=.01
        with self.assertRaises(ValueError): b.compare(base,variant,ids)
    def test_no_improvement_is_valid(self):
        base,variant,ids=self.fixture()
        self.assertFalse(b.compare(base,base,ids)["bilateral_selected_reduction_at_least_half"])

if __name__=="__main__": unittest.main()
