import unittest
import numpy as np
from lab.d4b7_geometry_concentration import concentration

class ConcentrationTests(unittest.TestCase):
    def test_single_muscle(self):
        f=np.ones((4,2,80))*100
        r=np.zeros((2,80,4))
        m=r.copy()
        m[:,0,:]=.1
        rows,_=concentration(f,f,r,m)
        for row in rows.values():
            self.assertAlmostEqual(row["1"]["absolute_share"],1)
            self.assertAlmostEqual(row["1"]["counterfactual_net_rms_Nm"],0)
    def test_uniform(self):
        f=np.ones((4,2,80))
        r=np.zeros((2,80,4))
        rows,_=concentration(f,f,r,r+.1)
        for row in rows.values():
            self.assertAlmostEqual(row["5"]["absolute_share"],5/80)
    def test_zero(self):
        f=np.ones((4,2,80))
        r=np.zeros((2,80,4))
        rows,_=concentration(f,f,r,r)
        for row in rows.values():
            self.assertIsNone(row["5"]["absolute_share"])
