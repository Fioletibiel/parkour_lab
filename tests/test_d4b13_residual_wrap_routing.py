import unittest
import xml.etree.ElementTree as ET
from lab import d4b13_residual_wrap_routing as b

class ResidualTests(unittest.TestCase):
    def fixture(self,n=3,second=False,duplicate=False):
        w='<PathWrap><wrap_object>w</wrap_object><range>-1 -1</range></PathWrap>'
        if second:
            w+='<PathWrap><wrap_object>v</wrap_object><range>-1 -1</range></PathWrap>'
        src=ET.fromstring('<root><WrapCylinder name="w"><quadrant>all</quadrant></WrapCylinder><WrapSphere name="v"><quadrant>all</quadrant></WrapSphere><Millard2012EquilibriumMuscle name="m"><GeometryPath>'+'<PathPoint/>'*n+w+'</GeometryPath></Millard2012EquilibriumMuscle></root>')
        route='<site site="a"/><geom geom="w_cylinder"/><site site="b"/>'
        if n>2:
            if duplicate: route+='<geom geom="w_cylinder"/>'
            route+='<site site="c"/>'
        root=ET.fromstring('<mujoco><worldbody><body><geom name="w_cylinder"/><geom name="v_sphere"/></body></worldbody><tendon><spatial name="m_tendon">'+route+'</spatial></tendon></mujoco>')
        return src,root
    def test_duplicate_native_wrap_candidates(self):
        src,root=self.fixture(3,duplicate=True)
        base,opts,kind,n=b.alternatives(src,root,"m")
        self.assertEqual(len(base),2)
        self.assertEqual(kind,"complete")
        self.assertEqual(n,1)
        self.assertEqual(set(opts),{((1,"w_cylinder",None),),((2,"w_cylinder",None),)})
    def test_two_wraps_two_sites_lossy(self):
        src,root=self.fixture(2,second=True)
        base,opts,kind,n=b.alternatives(src,root,"m")
        self.assertEqual(kind,"lossy")
        self.assertEqual(n,2)
        self.assertEqual(opts,[((1,"v_sphere",None),)])
    def test_two_wraps_three_sites_complete(self):
        src,root=self.fixture(3,second=True)
        base,opts,kind,n=b.alternatives(src,root,"m")
        self.assertEqual(kind,"complete")
        self.assertEqual(opts,[((1,"w_cylinder",None),(2,"v_sphere",None))])
        b.apply(root,"m",opts[0])
        route=b.b12.named_route(root,"m")
        self.assertEqual(b.route_spec(route),opts[0])
        self.assertEqual([x.get("site") for x in route.findall("site")],["a","b","c"])
    def test_no_consecutive_geoms(self):
        src,root=self.fixture()
        with self.assertRaises(ValueError):
            b.apply(root,"m",((1,"w_cylinder",None),(1,"v_sphere",None)))
    def test_missing_native_object(self):
        src,root=self.fixture(2,second=True)
        body=root.find(".//worldbody/body")
        body.remove(body.find("geom[@name='v_sphere']"))
        self.assertEqual(b.alternatives(src,root,"m")[2],"missing_native_geom")
    def test_replay_guard(self):
        r={"counts":{"eligible_routes":6,"edited_routes":6,"candidate_attempts":18,"invalid_candidates":0,"gap_changes":6,"sidesite_changes":0},"unsupported":{"multi_or_missing_wrap":4},"candidate_qualified":True,
           "comparison":{"by_joint":{k:{"actual_net_ablation_rms_Nm":51.524,"selected_reduction_fraction":.634966} for k in b.b10.KNEES}}}
        b.replay_gate(r)
        r["counts"]["edited_routes"]=5
        with self.assertRaises(ValueError): b.replay_gate(r)
if __name__=="__main__": unittest.main()
