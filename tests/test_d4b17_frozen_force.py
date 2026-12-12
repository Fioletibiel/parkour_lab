import unittest
import numpy as np
from lab import d4b17_frozen_force as x
class TestForce(unittest.TestCase):
    def test_compensation(self):
        w=np.ones((12,80));a=np.zeros_like(w);r=a.copy()
        r[:,0]=1;r[:,1]=-1
        old=x.metrics(w,a,r,[0,1])
        r[:,1]=0
        new=x.metrics(w,a,r,[0,1])
        self.assertEqual(x.reduction(old["selected"],new["selected"]),.5)
        self.assertFalse(x.regression(old,new))
    def test_sign(self):
        w=np.ones((12,80));a=np.ones_like(w)
        self.assertEqual(x.metrics(w,a,-a,[0])["selected"],24)
    def test_weight(self):
        w=np.ones((12,80));a=np.zeros_like(w);r=np.ones_like(w)
        self.assertNotEqual(x.metrics(w,a,r,[0]),x.metrics(w*2,a,r,[0]))
        with self.assertRaises(ValueError):x.metrics(-w,a,r,[0])
    def test_zero(self):
        with self.assertRaises(ValueError):x.reduction(0,0)
    def test_untouched(self):
        w=np.ones((12,80));a=np.zeros((12,80,4));b=a.copy();b[:,3,0]=1e-6
        with self.assertRaises(ValueError):x.unchanged(w,a,b,[3])
