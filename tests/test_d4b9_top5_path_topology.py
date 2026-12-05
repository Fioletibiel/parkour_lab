"""D4B9 source-free exact source path-type and no-name-export checks."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from lab import d4b9_top5_path_topology as m
from lab import d4b4_static_joint_moments as b4


def features():
    # Source-original total counts match frozen 2023 identity, but the
    # synthetic distribution need not resemble any actual muscle.
    out=[]
    for i in range(80):
        out.append({
            "fixed_path_points":4 if i<48 else 3,
            "moving_path_points":0,
            "conditional_path_points":0,
            "declared_path_wraps":2 if i<4 else (1 if i<42 else 0),
        })
    return out


def sample():
    sf=np.full((4,12,80),100.,dtype=float)
    nf=np.full_like(sf,100.)
    rs=np.zeros((12,80,4),dtype=float)
    rm=np.zeros_like(rs)
    return sf,nf,rs,rm


def selected():
    return {"knee_angle_r":np.arange(5,dtype=int),
            "knee_angle_l":np.arange(10,15,dtype=int)}


def xml_fixture():
    children=[]
    ff=features()
    for i,p in enumerate(ff):
        point="".join(f'<PathPoint name="p{j}"/>' for j in range(p["fixed_path_points"]))
        wraps="".join(f'<PathWrap name="w{j}"/>' for j in range(p["declared_path_wraps"]))
        children.append(
            f'<Millard2012EquilibriumMuscle name="m{i}">'
            f'<GeometryPath><PathPointSet>{point}</PathPointSet>'
            f'<PathWrapSet>{wraps}</PathWrapSet></GeometryPath>'
            '</Millard2012EquilibriumMuscle>'
        )
    return "<OpenSimDocument><MuscleSet>" + "".join(children) + "</MuscleSet></OpenSimDocument>"


class TopologyTriageTests(unittest.TestCase):
    def test_actual_context_tuple_uses_opensim_muscles_slot_five(self):
        class FakeMuscleSet:
            def getSize(self):
                return 80
            def get(self,i):
                return SimpleNamespace(getName=lambda: f"original_public_m{i}")
        context=[None]*13
        context[0]=SimpleNamespace()  # OpenSim Model; intentionally not subscriptable
        context[5]=FakeMuscleSet()
        self.assertEqual(
            m.runtime_muscle_names(tuple(context)),
            [f"original_public_m{i}" for i in range(80)]
        )
        with self.assertRaises(ValueError):
            m.runtime_muscle_names((None,)*6)

    def test_frozen_original_2023_topology_totals(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"public.xml"
            p.write_text(xml_fixture())
            fs,t=m.public_source_path_topology(p,[f"m{i}" for i in range(80)])
            self.assertEqual(len(fs),80)
            self.assertEqual(t["fixed_path_points"],288)
            self.assertEqual(t["declared_path_wraps"],46)
            self.assertEqual(t["muscles_with_declared_wrap"],42)
            self.assertEqual(t["moving_path_points"],0)
            self.assertEqual(t["conditional_path_points"],0)

    def test_original_source_order_not_just_set_is_required(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"public.xml"
            p.write_text(xml_fixture())
            swapped=[f"m{i}" for i in range(80)]
            swapped[0],swapped[1]=swapped[1],swapped[0]
            with self.assertRaises(ValueError):
                m.public_source_path_topology(p,swapped)

    def test_original_xml_missing_any_muscle_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"public.xml"
            p.write_text(xml_fixture().replace('<Millard2012EquilibriumMuscle name="m79">','<OtherMuscle name="m79">').replace('</Millard2012EquilibriumMuscle>', '</Millard2012EquilibriumMuscle>',1))
            with self.assertRaises(Exception):
                m.public_source_path_topology(p,[f"m{i}" for i in range(80)])

    def test_named_muscles_never_in_aggregate_categories(self):
        fs=features()
        row=m.category_counts(fs,np.full(80,3),np.arange(5))
        self.assertEqual(row["count"],5)
        self.assertEqual(row["with_declared_wrap"],5)
        self.assertEqual(row["sum_declared_wraps"],9)
        self.assertEqual(row["native_route_elements_median"],3.)
        self.assertNotIn("name",str(row).lower())
        self.assertNotIn("m0",str(row))

    def test_remaining_75_categories_complement_selection(self):
        fs=features()
        row=m.category_counts(fs,np.full(80,3),np.arange(5,80))
        self.assertEqual(row["count"],75)
        self.assertEqual(row["with_declared_wrap"],37)
        self.assertEqual(row["without_declared_wrap"],38)

    def test_duplicate_selected_indices_rejected(self):
        with self.assertRaises(ValueError):
            m.category_counts(features(),np.full(80,2),np.array([1,1,2,3,4]))

    def test_native_tendon_route_gate(self):
        context=[None]*13
        context[6]=SimpleNamespace(tendon_num=np.full(80,3))
        context[11]=np.arange(80)
        np.testing.assert_array_equal(m.native_tendon_route_counts(context),np.full(80,3))
        context[6].tendon_num[4]=0
        with self.assertRaises(ValueError):
            m.native_tendon_route_counts(context)

    def test_five_muscles_dominate_in_synthetic_holdout(self):
        sf,nf,rs,rm=sample()
        rm[:,0:5,b4.COORDINATES.index("knee_angle_r")]=.1
        rm[:,10:15,b4.COORDINATES.index("knee_angle_l")]=.1
        with patch.dict(m.HOLDOUT_SHARES,{"knee_angle_r":1.,"knee_angle_l":1.}):
            x=m.classify_fixed_top5(features(),np.full(80,3),selected(),sf,nf,rs,rm)
        for out in x["by_joint"].values():
            self.assertEqual(out["fixed_five_share_of_all80_abs_geometry_error"],1.)
            self.assertEqual(out["wrapped_source_muscles_share_of_all80_abs_geometry_error"],1.)
            self.assertEqual(len(out["source_geometry_contribution_fraction_for_each_frozen_rank_anonymous"]),5)
        self.assertEqual(x["selected_five_right_left_overlap"],0)

    def test_unwrapped_muscles_can_dominate_without_relabeling(self):
        sf,nf,rs,rm=sample()
        sel={"knee_angle_r":np.arange(42,47),
             "knee_angle_l":np.arange(47,52)}
        rm[:,42:47,b4.COORDINATES.index("knee_angle_r")]=.1
        rm[:,47:52,b4.COORDINATES.index("knee_angle_l")]=.1
        with patch.dict(m.HOLDOUT_SHARES,{"knee_angle_r":1.,"knee_angle_l":1.}):
            x=m.classify_fixed_top5(features(),np.full(80,3),sel,sf,nf,rs,rm)
        for out in x["by_joint"].values():
            self.assertEqual(out["selected_five"]["with_declared_wrap"],0)
            self.assertEqual(out["wrapped_source_muscles_share_of_all80_abs_geometry_error"],0.)

    def test_frozen_share_mismatch_rejected(self):
        sf,nf,rs,rm=sample()
        rm[:,:,b4.COORDINATES.index("knee_angle_r")]=.1
        rm[:,:,b4.COORDINATES.index("knee_angle_l")]=.1
        with self.assertRaises(ValueError):
            m.classify_fixed_top5(features(),np.full(80,3),selected(),sf,nf,rs,rm)

    def test_invalid_nonfinite_heldout_data_rejected(self):
        sf,nf,rs,rm=sample()
        nf[3,0,0]=float("nan")
        with self.assertRaises(ValueError):
            m.classify_fixed_top5(features(),np.full(80,3),selected(),sf,nf,rs,rm)

    def test_protocol_distinguishes_declared_vs_active_wraps(self):
        doc=(Path(__file__).resolve().parents[1]/"lab"/
             "D4B9_TOP5_PATH_TOPOLOGY_TRIAGE_PROTOCOL_2026-12-04.md").read_text()
        self.assertIn("before any D4B9 original-source native run",doc)
        self.assertIn("declared wrap is not an active wrap",doc)
        self.assertIn("NOT",doc)
        self.assertIn("No prereg",doc)


if __name__=="__main__":
    unittest.main()
