import unittest
import numpy as np
from lab import osn03b_point_force_balance as b

class ForcePairTests(unittest.TestCase):
    def test_pair_sign_and_balance(self):
        p=np.array([[0.,0.,0.],[0.,2.,0.]])
        f=b.reconstruct(p,["a","b"])
        np.testing.assert_allclose(f,[[0,1,0],[0,-1,0]])
        self.assertEqual(b.b.balance(f,p,np.zeros(2,dtype=int),1),(0.,0.))
    def test_same_body_segment(self):
        p=np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[2.,1.,0.]])
        f=b.reconstruct(p,["a","a","b","c"])
        np.testing.assert_allclose(f,[[0,0,0],[0,1,0],[1,-1,0],[-1,0,0]])
        self.assertEqual(b.b.balance(f,p,np.zeros(4,dtype=int),1),(0.,0.))
    def test_coincident(self):
        with self.assertRaisesRegex(ValueError,"COINCIDENT"):
            b.reconstruct(np.zeros((2,3)),["a","b"])
        np.testing.assert_allclose(b.reconstruct(np.zeros((2,3)),["a","a"]),0)
    def test_aggregate(self):
        self.assertEqual(b.summarize_stats([{"a_max_N":1.,"b_failures":2,"c_pass":True},
                                           {"a_max_N":3.,"b_failures":1,"c_pass":False}]),
                         {"a_max_N":3.,"b_failures":3,"c_pass":False})
if __name__=="__main__":unittest.main()
