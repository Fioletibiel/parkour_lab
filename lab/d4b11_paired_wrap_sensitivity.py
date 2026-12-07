"""D4B11: paired source/native path ablations, no anatomical repair."""
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import numpy as np
from lab import d4b4_static_joint_moments as b4
from lab import d4b8_frozen_top5_holdout as b8
from lab import d4b9_top5_path_topology as b9
from lab import d4b10_wrap_ablation as b10

STAGE="baseline"
TOL=1e-6

def source_remove(tree,names):
    names=set(names)
    matched=set()
    count=0
    for node in tree.getroot().findall(".//Millard2012EquilibriumMuscle"):
        name=node.get("name")
        if name not in names:
            continue
        if name in matched:
            raise ValueError("DUPLICATE_SOURCE_NAME")
        matched.add(name)
        gp=node.find("GeometryPath")
        if gp is None:
            raise ValueError("MISSING_SOURCE_PATH")
        n=0
        for parent in gp.iter():
            for child in list(parent):
                if child.tag=="PathWrap":
                    parent.remove(child)
                    n+=1
        if not n:
            raise ValueError("NO_SOURCE_WRAP")
        count+=n
    if matched!=names or not names:
        raise ValueError("SOURCE_TARGET_MISMATCH")
    return count

def pose_lengths(context,values):
    import opensim
    from osim2mujoco.checks import mujoco_compare as mc
    original,state,coords,names,defaults,muscles,native,data,direct,driven,couplers,tids,n_eq=context
    vals=dict(values)
    for dep,ind,cc in couplers:
        v=opensim.Vector(len(ind),0.)
        for k,name in enumerate(ind):
            v.set(k,vals[name])
        vals[dep]=b4.finite_number(cc.getFunction().calcValue(v),"SOURCE_COUPLING")
    for name in names:
        c=coords[name]
        if c.getLocked(state):
            if abs(c.getValue(state)-vals[name])>1e-10:
                raise ValueError("LOCKED_COORD")
        else:
            c.setValue(state,vals[name],False)
    original.realizePosition(state)
    eq=state.getQErr()
    if any(abs(b4.finite_number(eq.get(i),"SOURCE_QERR"))>b4.EQ_LIMIT for i in range(eq.size())):
        raise ValueError("SOURCE_EQUALITY")
    s=np.array([muscles.get(i).getLength(state) for i in range(80)])
    mc.set_pose(native,data,direct,driven,vals)
    residual,rows=mc.equality_residual(native,data)
    if rows!=n_eq or abs(b4.finite_number(residual,"NATIVE_EQ"))>b4.EQ_LIMIT:
        raise ValueError("NATIVE_EQUALITY")
    m=np.asarray(data.ten_length[tids],dtype=float).copy()
    if any(x.shape!=(80,) or not np.all(np.isfinite(x)) or np.any(x<0) for x in (s,m)):
        raise ValueError("INVALID_LENGTH")
    return s,m

def poses(context):
    for knees,hips in b8.validate_heldout_pose_grid():
        for k,h in zip(knees,hips):
            base=dict(context[4])
            base.update(zip(("knee_angle_r","knee_angle_l"),k))
            base.update(zip(("hip_flexion_r","hip_flexion_l"),h))
            yield base

def measure(context):
    lengths=np.zeros((2,12,80))
    arms=np.zeros((2,12,80,4))
    arms10=np.zeros_like(arms)
    for p,base in enumerate(poses(context)):
        lengths[:,p,:]=pose_lengths(context,base)
        for j,k in enumerate(b4.COORDINATES):
            for h,out in ((b4.FD_H,arms),(b4.FD_10H,arms10)):
                plus=dict(base);minus=dict(base)
                plus[k]+=h;minus[k]-=h
                a=np.asarray(pose_lengths(context,plus))
                z=np.asarray(pose_lengths(context,minus))
                out[:,p,:,j]=-(a-z)/(2*h)
    good=np.mean(np.abs(arms-arms10)<=TOL,axis=(1,2,3))
    if np.any(good<.99):
        raise ValueError("FD_GATE")
    return lengths,arms,arms10

def compiled_route_gate(before,after,counts):
    a=np.asarray(before);b=np.asarray(after);c=np.asarray(counts)
    if a.shape!=(80,) or b.shape!=a.shape or c.shape!=a.shape or np.any(c<0) or not np.array_equal(a-b,c):
        raise ValueError("COMPILED_ROUTE_DELTA")
    return int(c.sum())

def summarize(base,variant,fixed,nf,rs,rm):
    l,a,a10=base
    v,b,b10h=variant
    if l.shape!=(2,12,80) or v.shape!=l.shape or a.shape!=(2,12,80,4) or any(x.shape!=a.shape for x in (b,a10,b10h)):
        raise ValueError("SHAPE")
    if any(not np.all(np.isfinite(x)) for x in (l,v,a,b,a10,b10h,nf,rs,rm)):
        raise ValueError("NONFINITE")
    if nf.shape!=(4,12,80) or rs.shape!=a[0].shape or rm.shape!=a[1].shape:
        raise ValueError("BASELINE_SHAPE")
    if np.max(np.abs(a[0]-rs))>TOL or np.max(np.abs(a[1]-rm))>TOL:
        raise ValueError("ORIGINAL_ARM_REPLAY")
    if set(fixed)!=set(b10.KNEES) or any(len(set(fixed[k]))!=5 for k in b10.KNEES):
        raise ValueError("FROZEN_SELECTION")
    union=sorted(set(int(i) for k in b10.KNEES for i in fixed[k]))
    if len(union)!=10 or min(union)<0 or max(union)>=80:
        raise ValueError("UNION")
    rest=[i for i in range(80) if i not in union]
    dl=np.abs(v-l);da=np.abs(b-a)
    if max(float(dl[:,:,rest].max()),float(da[:,:,rest,:].max()))>TOL:
        raise ValueError("UNSELECTED_GEOMETRY_CHANGED")
    sensitivities={}
    for i,engine in enumerate(("source","native")):
        x=dl[i][:,union];y=da[i][:,union,:]
        sensitivities[engine]=dict(length_changed_fraction=float(np.mean(x>TOL)),length_max_abs_delta_m=float(x.max()),
            arm_changed_fraction=float(np.mean(y>TOL)),arm_max_abs_delta_m=float(y.max()),
            selected_fd_baseline_agreement=float(np.mean(np.abs(a[i][:,union,:]-a10[i][:,union,:])<=TOL)),
            selected_fd_variant_agreement=float(np.mean(np.abs(b[i][:,union,:]-b10h[i][:,union,:])<=TOL)))
    joints={}
    for k in b10.KNEES:
        j=b4.COORDINATES.index(k)
        ids=list(fixed[k])
        def error(s,m):
            return float(np.sum(np.abs(nf[3][:,ids]*(m[:,ids,j]-s[:,ids,j]))))
        orig=error(a[0],a[1]);source_only=error(b[0],a[1]);both=error(b[0],b[1])
        if orig<=0:
            raise ValueError("ZERO_BASELINE")
        joints[k]=dict(baseline_Nm_sum=orig,source_only_ablation_Nm_sum=source_only,
            both_ablation_Nm_sum=both,both_reduction_fraction=1-both/orig)
    source_active=sensitivities["source"]["length_changed_fraction"]>0
    native_active=sensitivities["native"]["length_changed_fraction"]>0
    strong=all(x["both_reduction_fraction"]>=.5 for x in joints.values())
    decision=("PRIORITIZE_NATIVE_WRAP_ENGAGEMENT" if source_active and not native_active and strong else
              "PRIORITIZE_FIXED_POINTS_AND_COORDINATES" if not source_active and not native_active else
              "INSPECT_WRAP_PLACEMENT_AND_PATH_MAPPING")
    return dict(sensitivity=sensitivities,knees=joints,decision=decision,
                unselected_length_max_abs_delta_m=float(dl[:,:,rest].max()),
                unselected_arm_max_abs_delta_m=float(da[:,:,rest,:].max()))

def positive_control(context,site_name,union):
    import mujoco
    native=context[6];data=context[7]
    site=mujoco.mj_name2id(native,mujoco.mjtObj.mjOBJ_SITE,site_name)
    if site<0:
        raise ValueError("POSITIVE_SITE_MISSING")
    p=next(iter(poses(context)))
    base=pose_lengths(context,p)[1]
    pos=native.site_pos[site].copy()
    max_delta=0.
    try:
        for i in range(3):
            for sign in (-1,1):
                native.site_pos[site]=pos
                native.site_pos[site,i]+=sign*.02
                # A direct forward call makes the changed local site position observable.
                mujoco.mj_forward(native,data)
                m=np.asarray(data.ten_length[context[11]],dtype=float)
                if not np.all(np.isfinite(m)):
                    raise ValueError("POSITIVE_NONFINITE")
                max_delta=max(max_delta,float(np.max(np.abs(m[union]-base[union]))))
    finally:
        native.site_pos[site]=pos
        mujoco.mj_forward(native,data)
    replay=pose_lengths(context,p)[1]
    if max_delta<=TOL or np.max(np.abs(replay-base))>1e-9:
        raise ValueError("POSITIVE_CONTROL_FAILED")
    return max_delta

def run():
    global STAGE
    setup=b4.setup_full_model
    held=b8.holdout_metrics
    state={}
    def capture_setup(path,xml):
        context,aids,fmax=setup(path,xml)
        state.update(path=Path(path),xml=Path(xml),context=context,names=b9.runtime_muscle_names(context))
        return context,aids,fmax
    def capture_hold(sf,nf,rs,rm,fixed,cohort):
        global STAGE
        r=held(sf,nf,rs,rm,fixed,cohort)
        if cohort!="all_12_states":
            return r
        STAGE="prepare_variants"
        union=sorted(set(int(i) for k in b10.KNEES for i in fixed[k]))
        if len(union)!=10:
            raise ValueError("FROZEN_UNION")
        names=[state["names"][i] for i in union]
        source=ET.parse(state["path"])
        native=ET.parse(state["xml"])
        sc=source_remove(source,names)
        route_map={x.get("name"):x for x in native.getroot().findall("./tendon/spatial")}
        counts=np.zeros(80,dtype=int)
        for i in union:
            counts[i]=len(route_map[state["names"][i]+"_tendon"].findall("geom"))
        site_name=route_map[names[0]+"_tendon"].find("site").get("site")
        nc=b10.remove_wraps(native,[x+"_tendon" for x in names])
        if sc!=12 or nc!=12:
            raise ValueError("D4B9_D4B10_WRAP_COUNT_REPLAY")
        src=state["path"].with_name("d4b11_transient_source.osim")
        xml=state["xml"].with_name("d4b11_transient_native.xml")
        try:
            source.write(src,encoding="utf-8",xml_declaration=True)
            native.write(xml,encoding="utf-8",xml_declaration=True)
            STAGE="compile_variants"
            variant=b4.p1.setup_model(src,xml)
            original=state["context"]
            if b9.runtime_muscle_names(variant)!=state["names"]:
                raise ValueError("VARIANT_NAME_ORDER")
            compiled=compiled_route_gate(b9.native_tendon_route_counts(original),b9.native_tendon_route_counts(variant),counts)
            STAGE="positive_control"
            positive=positive_control(original,site_name,union)
            STAGE="baseline_geometry"
            base=measure(original)
            STAGE="variant_geometry"
            other=measure(variant)
            STAGE="paired_comparison"
            state["result"]=summarize(base,other,fixed,nf,rs,rm)
            state["result"].update(source_wraps_removed=sc,native_geom_elements_removed=nc,
                compiled_route_elements_removed=compiled,positive_control_max_length_change_m=positive)
        finally:
            src.unlink(missing_ok=True)
            xml.unlink(missing_ok=True)
        return r
    b4.setup_full_model=capture_setup
    b8.holdout_metrics=capture_hold
    try:
        baseline=b9.run()
    finally:
        b4.setup_full_model=setup
        b8.holdout_metrics=held
    if baseline["status"]!=b9.STATUS or "result" not in state:
        raise ValueError("BASELINE_NOT_VALID")
    return dict(status="PAIRED_SENSITIVITY_VALID_MEASURED",comparison=state["result"],
                actual_converter_corrected=False,independent_converter_fit_holdout=False,clinical_or_wearable_go=False)

def main():
    try:
        result=run()
        payload=json.dumps(result,sort_keys=True,allow_nan=False)
    except Exception as exc:
        print("D4B11_WRAP_FINAL",json.dumps(dict(status="ERROR",stage=STAGE,error_type=type(exc).__name__)))
        return 1
    print("D4B11_WRAP_AGGREGATE",payload)
    print("D4B11_WRAP_FINAL",result["status"],"converter_corrected=false")
    return 0

if __name__=="__main__":
    sys.exit(main())
