"""OSN01 numerical tests using wholly synthetic arrays only."""
import unittest
import numpy as np
from lab import osn01_native_static as x

class ContractTests(unittest.TestCase):
    def fixture(self):
        l=np.ones((12,80));r=np.full((12,80,4),.02)
        f=np.ones((4,12,80))*100
        return dict(L=l,fd=r.copy(),fd10=r.copy(),api=r.copy(),F=f,
                    held=np.broadcast_to(np.array(x.ACT)[:,None,None],f.shape).copy(),
                    res=np.zeros_like(f),ones=0,clamped=0)
    def test_signed_stencils_at_both_boundaries_and_interior(self):
        def l(p):return np.array([2+3*p["q"]+4*p["q"]**2])
        for q,one in [(0,True),(.5,False),(1,True)]:
            for h in (1e-6,1e-5):
                a,actual=x.signed_arm(l,{"q":q},"q",0,1,h)
                self.assertEqual(actual,one)
                np.testing.assert_allclose(a,[-3-8*q],atol=1e-8)
    def test_stencil_rejects_bad_range(self):
        with self.assertRaises(ValueError):x.stencil(2,0,1,1e-6)
        with self.assertRaises(ValueError):x.stencil(.5,.499999,.500001,1e-3)
    def test_nominal_pass(self):
        a,b=self.fixture(),self.fixture()
        self.assertTrue(x.aggregate(a,b,np.full(80,100.))["contract_pass"])
    def test_sign_failure(self):
        a,b=self.fixture(),self.fixture()
        b["api"]*=-1
        self.assertFalse(x.aggregate(a,b,np.full(80,100.))["gates"]["api"])
    def test_history_force_and_mapping_mutation(self):
        a,b=self.fixture(),self.fixture()
        a["F"][:,:,0]=50
        b["F"][:,:,1]=50
        out=x.aggregate(a,b,np.full(80,100.))
        self.assertFalse(out["gates"]["history_force"])
    def test_equilibrium_and_fd_thresholds(self):
        a,b=self.fixture(),self.fixture()
        b["res"][0,0,0]=1.01e-6
        b["fd10"][0,:4,0]+=2e-6
        out=x.aggregate(a,b,np.full(80,100.))
        self.assertFalse(out["gates"]["equilibrium"])
        self.assertFalse(out["gates"]["fd"])
    def test_nonfinite_and_bad_force(self):
        with self.assertRaises(ValueError):x.finite([float("nan")],(1,))
        a=self.fixture()
        a["F"][0,0,0]=-1
        with self.assertRaises(ValueError):x.compare_moments(a["F"],a["api"],a["fd"])
    def test_moment_identity_and_magnitude(self):
        a=self.fixture()
        a["api"][:,:,0]+=.001
        m=x.compare_moments(a["F"],a["api"],a["fd"])
        self.assertLessEqual(m["identity_max_Nm"],1e-8)
        self.assertAlmostEqual(m["by_coordinate"][x.KEYS[0]]["max_abs_Nm"],8.)
    def test_distinct_poses(self):
        self.assertEqual(len(set(x.REGRESSION+x.FRESH)),12)

if __name__=="__main__":unittest.main()
