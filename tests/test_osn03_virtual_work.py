import unittest
import numpy as np
from lab import osn03_virtual_work as b

class VirtualWorkTests(unittest.TestCase):
    def test_rotating_arm_analytic(self):
        # At theta=0, moving station (1,0,0), fixed (1,1,0).
        # Unit tensile forces act along +/-y; expected torque +1 Nm.
        f=np.array([[0.,1.,0.],[0.,-1.,0.]])
        h=1e-6
        d=np.array([[0.,np.sin(h)/h,0.],[0.,0.,0.]])
        ids=np.array([0,0])
        self.assertAlmostEqual(b.project(f,d,ids,1)[0],1.,places=10)
        self.assertAlmostEqual(b.project(-f,d,ids,1)[0],-1.,places=10)
        self.assertAlmostEqual(b.project(f,d+[3.,4.,5.],ids,1)[0],1.,places=10)
        self.assertEqual(b.balance(f,np.array([[1.,0.,0.],[1.,1.,0.]]),ids,1),(0.,0.))
    def test_transform_station(self):
        p=np.array([[1.,2.,3.],[0.,0.,0.]])
        r=np.array([[[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]],np.eye(3)])
        np.testing.assert_allclose(b.station_positions(p,r,np.array([0,1]),np.array([[2.,0.,0.],[1.,2.,3.]])),[[1.,4.,3.],[1.,2.,3.]])
    def test_aggregate_muscles(self):
        f=np.array([[1.,0.,0.],[2.,0.,0.],[3.,0.,0.]])
        d=np.ones((3,3))
        np.testing.assert_allclose(b.project(f,d,np.array([0,1,0]),2),[4.,2.])
        with self.assertRaises(ValueError): b.project(f,d,np.array([0,2,0]),2)
    def test_metric_boundary(self):
        a=np.zeros((12,80,4));c=a.copy()
        c[0,0,0]=.0001
        self.assertEqual(b.metric(a,c)["over_0p1mm"],0)
        c[0,0,1]=.00010001
        self.assertEqual(b.metric(a,c)["over_0p1mm"],1)
    def test_classification(self):
        good={"over_0p1mm":0};bad={"over_0p1mm":1}
        self.assertEqual(b.classify(good,bad,1.),"SUPPORTS_COUPLED_FD_ONLY")
        self.assertEqual(b.classify(bad,good,1.),"SUPPORTS_API_ONLY")
        self.assertEqual(b.classify(good,good,1.),"SUPPORTS_BOTH")
        self.assertEqual(b.classify(bad,bad,1.),"SUPPORTS_NEITHER")
        self.assertEqual(b.classify(good,good,.98),"VIRTUAL_WORK_FD_CONVERGENCE_FAIL")
if __name__=="__main__": unittest.main()
