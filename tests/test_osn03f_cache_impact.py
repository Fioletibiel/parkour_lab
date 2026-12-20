import unittest
import numpy as np
from lab.osn03f_cache_impact import segment_length,projected,stat

class ImpactTests(unittest.TestCase):
    def test_surface_arc_not_chord(self):
        points=np.array([[0,0,0],[1,0,0],[2,0,0],[3,0,0]],float)
        self.assertEqual(segment_length(points,[None,"a","a",None],[0,0,1.5,0]),(3.5,1))
    def test_different_wrap_objects(self):
        points=np.array([[i,0,0] for i in range(6)],float)
        self.assertEqual(segment_length(points,[None,"a","a","b","b",None],[0,0,2,0,3,0]),(8,2))
    def test_bad_pair(self):
        with self.assertRaises(ValueError):
            segment_length(np.array([[0,0,0],[1,0,0]],float),[None,"a"],[0,0])
    def test_project_signed_channels(self):
        f=np.zeros((2,2,3));f[1,0,2]=.1
        v=np.zeros((1,2,2,3));v[0,1,0,2]=1.
        np.testing.assert_allclose(projected(f,np.array([-.03]),(v,np.array([[1.]]),0,0)),[[.1],[-.03]])
    def test_signed_aggregate(self):
        g={};stat(g,"value",[-.2,.03,.2],.1)
        self.assertEqual(g["value"],dict(n=3,signed_min=-.2,signed_max=.2,max_abs=.2,over=2))

if __name__=="__main__":unittest.main()
