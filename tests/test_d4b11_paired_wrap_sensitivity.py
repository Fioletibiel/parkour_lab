import unittest
import xml.etree.ElementTree as ET
import numpy as np
from lab import d4b11_paired_wrap_sensitivity as b
from lab import d4b4_static_joint_moments as b4
from lab import d4b10_wrap_ablation as b10

class PairedTests(unittest.TestCase):
    def test_source_selective_removal(self):
        tree=ET.ElementTree(ET.fromstring('<root><Millard2012EquilibriumMuscle name="a"><GeometryPath><PathPoint/><PathWrapSet><objects><PathWrap/></objects></PathWrapSet></GeometryPath></Millard2012EquilibriumMuscle><Millard2012EquilibriumMuscle name="b"><GeometryPath><PathWrap/></GeometryPath></Millard2012EquilibriumMuscle></root>'))
        self.assertEqual(b.source_remove(tree,["a"]),1)
        self.assertEqual(len(tree.findall(".//PathPoint")),1)
        self.assertEqual(len(tree.findall(".//PathWrap")),1)
    def test_missing_source_wrap_rejected(self):
        tree=ET.ElementTree(ET.fromstring("<root/>"))
        with self.assertRaises(ValueError): b.source_remove(tree,["a"])
    def test_compiled_delta(self):
        a=np.full(80,4);c=np.zeros(80,dtype=int);c[:10]=1
        self.assertEqual(b.compiled_route_gate(a,a-c,c),10)
        with self.assertRaises(ValueError): b.compiled_route_gate(a,a,c)
    def fixture(self):
        l=np.ones((2,12,80));a=np.zeros((2,12,80,4))
        ids={b10.KNEES[0]:list(range(5)),b10.KNEES[1]:list(range(5,10))}
        for k in b10.KNEES: a[0,:,ids[k],b4.COORDINATES.index(k)]=.03
        return (l,a,a.copy()),ids,np.ones((4,12,80))
    def test_source_sensitive_native_null(self):
        base,ids,nf=self.fixture(); l,a,_=base
        v=l.copy();v[0,:,:10]+=.03;z=a.copy();z[0]=0
        r=b.summarize(base,(v,z,z.copy()),ids,nf,a[0],a[1])
        self.assertEqual(r["decision"],"PRIORITIZE_NATIVE_WRAP_ENGAGEMENT")
    def test_both_null(self):
        base,ids,nf=self.fixture();l,a,_=base
        r=b.summarize(base,base,ids,nf,a[0],a[1])
        self.assertEqual(r["decision"],"PRIORITIZE_FIXED_POINTS_AND_COORDINATES")
    def test_unselected_change_rejected(self):
        base,ids,nf=self.fixture();l,a,_=base;v=l.copy();v[0,:,20]+=.02
        with self.assertRaises(ValueError): b.summarize(base,(v,a,a.copy()),ids,nf,a[0],a[1])
    def test_baseline_replay_rejected(self):
        base,ids,nf=self.fixture();l,a,_=base
        with self.assertRaises(ValueError): b.summarize(base,base,ids,nf,a[0]+.01,a[1])
if __name__=="__main__": unittest.main()
