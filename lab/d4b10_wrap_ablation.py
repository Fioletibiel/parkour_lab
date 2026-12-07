"""D4B10 native-only wrap removal, not a physical repair. Aggregate outputs only."""
from pathlib import Path
import json
import sys
import xml.etree.ElementTree as ET
import numpy as np
from lab import d4b4_static_joint_moments as b4
from lab import d4b6_torque_error_attribution as b6
from lab import d4b8_frozen_top5_holdout as b8
from lab import d4b9_top5_path_topology as b9

STAGE = "baseline"
KNEES = ("knee_angle_r", "knee_angle_l")

def remove_wraps(tree, names):
    names=set(names)
    if not names:
        raise ValueError("EMPTY_TARGETS")
    matched=set()
    removed=0
    for route in tree.getroot().findall("./tendon/spatial"):
        name=route.get("name")
        if name not in names:
            continue
        if name in matched:
            raise ValueError("DUPLICATE_TARGET")
        matched.add(name)
        geoms=route.findall("geom")
        if not geoms or len(route.findall("site"))<2:
            raise ValueError("WRAP_OR_FIXED_SITES_MISSING")
        for geom in geoms:
            route.remove(geom)
            removed+=1
    if matched!=names:
        raise ValueError("TARGET_ROUTE_MISMATCH")
    return removed

def compare(base, variant, fixed):
    s,n,a,b=map(np.asarray,base)
    t,m,c,d=map(np.asarray,variant)
    if s.shape!=(4,12,80) or n.shape!=s.shape or t.shape!=s.shape or m.shape!=s.shape or a.shape!=(12,80,4) or any(x.shape!=a.shape for x in (b,c,d)):
        raise ValueError("TENSOR_SHAPE")
    if any(not np.all(np.isfinite(x)) for x in (s,n,a,b,t,m,c,d)):
        raise ValueError("NONFINITE")
    if np.max(np.abs(a-c))>1e-8 or np.max(np.abs(s-t))>1e-4:
        raise ValueError("SOURCE_REPLAY")
    if set(fixed)!=set(KNEES) or any(len(set(fixed[k]))!=5 for k in KNEES):
        raise ValueError("BAD_FROZEN_SELECTION")
    union=sorted(set(fixed[KNEES[0]])|set(fixed[KNEES[1]]))
    if len(union)!=10 or min(union)<0 or max(union)>=80:
        raise ValueError("BAD_FROZEN_UNION")
    rest=[i for i in range(80) if i not in union]
    invariance=float(np.max(np.abs(b[:,rest,:]-d[:,rest,:])))
    if invariance>1e-6:
        raise ValueError("UNSELECTED_ARM_CHANGED")
    def rms(x): return float(np.sqrt(np.mean(np.square(x))))
    out={}
    for j,k in enumerate(b4.COORDINATES):
        e=np.abs(n[3]*(b[:,:,j]-a[:,:,j]))
        f=np.abs(n[3]*(d[:,:,j]-a[:,:,j]))
        ids=fixed[k] if k in KNEES else union
        old=float(e[:,ids].sum())
        new=float(f[:,ids].sum())
        out[k]=dict(
            full_fixed_force_abs_error_baseline_Nm_sum=float(e.sum()),
            full_fixed_force_abs_error_ablation_Nm_sum=float(f.sum()),
            selected_fixed_force_abs_error_baseline_Nm_sum=old,
            selected_fixed_force_abs_error_ablation_Nm_sum=new,
            selected_reduction_fraction=1-new/old if old>0 else None,
            actual_net_baseline_rms_Nm=rms(np.sum(n[3]*b[:,:,j]-s[3]*a[:,:,j],axis=1)),
            actual_net_ablation_rms_Nm=rms(np.sum(m[3]*d[:,:,j]-t[3]*c[:,:,j],axis=1)))
    supported=all(out[k]["selected_reduction_fraction"] is not None and out[k]["selected_reduction_fraction"]>=.5 for k in KNEES)
    return dict(by_joint=out, unselected_arm_max_abs_change_m=invariance,
                bilateral_selected_reduction_at_least_half=supported)

def run():
    global STAGE
    setup=b4.setup_full_model
    held=b8.holdout_metrics
    state={}
    def capture_setup(path, xml):
        context,aids,fmax=setup(path,xml)
        state.update(path=path,xml=xml,names=b9.runtime_muscle_names(context))
        return context,aids,fmax
    def capture_hold(sf,nf,rs,rm,fixed,cohort):
        global STAGE
        result=held(sf,nf,rs,rm,fixed,cohort)
        if cohort!="all_12_states":
            return result
        STAGE="native_xml_ablation"
        union=set(int(i) for k in KNEES for i in fixed[k])
        if len(union)!=10:
            raise ValueError("FROZEN_UNION_MISMATCH")
        tree=ET.parse(state["xml"])
        removed=remove_wraps(tree,[state["names"][i]+"_tendon" for i in union])
        variant=Path(state["xml"]).with_name("d4b10_transient_ablation.xml")
        tree.write(variant,encoding="utf-8",xml_declaration=True)
        try:
            STAGE="variant_compile"
            context,aids,fmax=setup(state["path"],variant)
            STAGE="variant_measurement"
            tensors=[]
            for knees,hips in b8.validate_heldout_pose_grid():
                capture={}
                def summarize(s,n,a,b,a10,b10,cohort):
                    v=b6.summarize_attribution(s,n,a,b,a10,b10,cohort)
                    capture["arrays"]=tuple(np.asarray(x).copy() for x in (s,n,a,b))
                    return v
                v=b4.measure_cohort(context,aids,fmax,knees,hips,"highflex_grid",summarizer=summarize)
                if v["status"]!=b6.STATUS or v["poses"]!=4 or v["source_equilibrium_failures"]!=0:
                    raise ValueError("VARIANT_NATIVE_GATES")
                tensors.append(capture["arrays"])
            pooled=tuple(np.concatenate([row[i] for row in tensors],axis=1 if i<2 else 0) for i in range(4))
            STAGE="paired_comparison"
            state["comparison"]=compare((sf,nf,rs,rm),pooled,fixed)
            state["removed"]=removed
        finally:
            variant.unlink(missing_ok=True)
        return result
    b4.setup_full_model=capture_setup
    b8.holdout_metrics=capture_hold
    try:
        baseline=b9.run()
    finally:
        b4.setup_full_model=setup
        b8.holdout_metrics=held
    if baseline["status"]!=b9.STATUS or "comparison" not in state:
        raise ValueError("BASELINE_OR_VARIANT_MISSING")
    return dict(status="ABLATION_VALID_MEASURED", baseline_D4B9_replayed=True,
                target_routes=10, removed_native_geom_elements=state["removed"],
                comparison=state["comparison"], actual_converter_corrected=False,
                independent_converter_fit_holdout=False, clinical_or_wearable_go=False)

def main():
    try:
        result=run()
        payload=json.dumps(result,sort_keys=True,allow_nan=False)
    except Exception as exc:
        print("D4B10_ABLATION_FINAL",json.dumps(dict(status="ERROR",stage=STAGE,error_type=type(exc).__name__)))
        return 1
    print("D4B10_ABLATION_AGGREGATE",payload)
    print("D4B10_ABLATION_FINAL",result["status"],"converter_corrected=false")
    return 0

if __name__=="__main__":
    sys.exit(main())
