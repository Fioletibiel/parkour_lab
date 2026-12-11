"""Synthetic contract and deliberate fault-injection tests."""
import unittest
import numpy as np
from lab import d4b16_hybrid_geometry as exp

class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.names=tuple("m"+str(i) for i in range(80))
        self.sel=self.names[:2]
        self.p={k:.2 for k in exp.b4.COORDINATES}
        self.s=np.arange(80)*.001+.1
        self.m=self.s+.01
        self.sa=np.tile(np.array([.02,-.03,.04,-.05]),(80,1))
        self.ma=self.sa+.005
        self.order=np.arange(79,-1,-1)
    def pair(self,p):
        q=np.array([p[k] for k in exp.b4.COORDINATES])
        return np.stack((self.s-self.sa@q,(self.m-self.ma@q)[self.order]))
    def adapter(self,**kwargs):
        return exp.Adapter(self.pair,self.names,self.names,tuple(self.names[i] for i in self.order),self.sel,**kwargs)
    def test_named_permutation_and_sign(self):
        a=self.adapter()
        l,r=a.evaluate(self.p)
        q=np.array([self.p[k] for k in exp.b4.COORDINATES])
        s=self.s-self.sa@q;m=self.m-self.ma@q
        exp.check_mapping(l,r,s,m,self.sa,self.ma,[0,1],list(range(2,80)))
        np.testing.assert_allclose(r[:2],self.sa[:2],atol=1e-8)
        f=exp.derivatives(a.length,self.p,1e-6)
        g=exp.derivatives(a.length,self.p,1e-5)
        exp.check_derivatives(r,f,g,[0,1])
        with self.assertRaisesRegex(ValueError,"ADAPTER_FD_GATE"):
            exp.check_derivatives(-r,f,g,[0,1])
    def test_mislabeled_permutation_rejected_by_reference(self):
        bad=exp.Adapter(self.pair,self.names,self.names,self.names,self.sel)
        l,r=bad.evaluate(self.p)
        q=np.array([self.p[k] for k in exp.b4.COORDINATES])
        with self.assertRaisesRegex(ValueError,"ADAPTER_ROUTE_REGRESSION"):
            exp.check_mapping(l,r,self.s-self.sa@q,self.m-self.ma@q,self.sa,self.ma,[0,1],list(range(2,80)))
    def test_duplicates_missing_and_units(self):
        for names in (self.names[:-1],self.names[:-1]+(self.names[0],)):
            with self.assertRaisesRegex(ValueError,"NAME_MAPPING"):
                exp.Adapter(self.pair,self.names,self.names,names,self.sel)
        for kw in (dict(length_unit="mm"),dict(angle_unit="deg"),dict(sign="positive_dL_dq")):
            with self.assertRaisesRegex(ValueError,"UNIT_SIGN_CONTRACT"):
                self.adapter(**kw)
    def test_nonfinite(self):
        a=self.adapter()
        a.observe_pair=lambda p:np.full((2,80),np.nan)
        with self.assertRaisesRegex(ValueError,"ARRAY_CONTRACT"):
            a.length(self.p)
    def test_midpoints(self):
        p=exp.b15.fresh_poses({})
        m=exp.midpoint_poses({})
        self.assertEqual(len(m),20)
        for i,v in enumerate(m):
            for k in exp.b15.COORDS:
                self.assertAlmostEqual(v[k],(p[i][k]+p[i+1][k])/2)
    def test_selected_fd_gate_cannot_hide_local_failure(self):
        a=np.zeros((80,4));b=a.copy();b[0,0]=2e-6
        with self.assertRaisesRegex(ValueError,"ADAPTER_FD_GATE"):
            exp.check_derivatives(a,a,b,[0,1])
    def test_screen_rejects_arm_increment(self):
        groups={"unresolved_two":[0,1],"other_selected":list(range(2,10)),"remaining":list(range(10,80))}
        l=np.zeros((20,80));a=np.zeros((20,80,4))
        a[1,10,0]=.004;a[2,10,0]=-.004
        self.assertFalse(exp.screen_pass(exp.summarize(l,a,groups)))

if __name__=="__main__":
    unittest.main()
