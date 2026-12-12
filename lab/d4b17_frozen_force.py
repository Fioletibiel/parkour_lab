import json
import sys
import xml.etree.ElementTree as ET
import numpy as np
from lab import d4b16_hybrid_geometry as h
from lab import d4b15_fresh_state_geometry as b15
from lab import d4b13_residual_wrap_routing as b13
from lab import d4b12_source_range_routing as b12
from lab import d4b4_static_joint_moments as b4

STAGE="preflight"
EPS=1e-8

def metrics(w,a,r,ids):
    w=h.finite(w,(12,80))
    a=h.finite(a,(12,80));r=h.finite(r,(12,80))
    if np.any(w<0): raise ValueError("NEGATIVE_WEIGHT")
    e=w*(r-a)
    g=e.sum(axis=1)
    if np.max(np.abs(g-((w*r).sum(axis=1)-(w*a).sum(axis=1))))>EPS or np.any(np.abs(g)>np.abs(e).sum(axis=1)+EPS):
        raise ValueError("SUM_CONTRACT")
    return dict(selected=float(np.abs(e[:,ids]).sum()),all=float(np.abs(e).sum()),
                rms=float(np.sqrt(np.mean(g*g))),maximum=float(np.max(np.abs(g))))

def reduction(old,new):
    if old<=0: raise ValueError("ZERO_DENOMINATOR")
    return 1-new/old

def unchanged(w,a,b,rest):
    if np.max(np.abs(w[:,rest,None]*(a[:,rest,:]-b[:,rest,:])))>EPS:
        raise ValueError("UNTOUCHED_CONTRIBUTION")

def regression(old,new):
    return new["rms"]<=old["rms"]+EPS and new["all"]<=old["all"]+EPS

def observer(state,fixed,combined,final,trial,replay,frozen):
    global STAGE
    STAGE="replay"
    b15.replay_gate(replay)
    s,n,a,b=frozen
    w=h.finite(n[3],(12,80))
    groups=b15.groups_from_routes(state,fixed,final)
    idx=groups["unresolved_two"];rest=groups["other_selected"]+groups["remaining"]
    names=state["names"]
    poses=list(b15.b11.poses(state["context"]))
    if len(poses)!=12: raise ValueError("POSE_COUNT")
    arrays={}
    for label,root in (("base",combined),("native",final)):
        STAGE=label+"_reference"
        xml=trial.with_name("d4b17_"+label+"_ephemeral.xml")
        try:
            ET.ElementTree(root).write(xml,encoding="utf-8",xml_declaration=True)
            ctx=b4.p1.setup_model(state["path"],xml)
            if b13.b9.runtime_muscle_names(ctx)!=names: raise ValueError("NAMES")
            l,r,c=h.reference(ctx,poses)
            if np.max(np.abs(r[0]-a))>EPS: raise ValueError("SOURCE_REPLAY")
            if label=="base" and np.max(np.abs(r[1]-b))>1e-6: raise ValueError("BASE_REPLAY")
            arrays[label]=(l,r,c)
            if label=="native":
                import opensim
                knees=[(p["knee_angle_r"],p["knee_angle_l"]) for p in poses]
                hips=[(p["hip_flexion_r"],p["hip_flexion_l"]) for p in poses]
                fk=b4.p0.verify_one_cohort(opensim.Model(str(state["path"])),xml,knees,hips,"frozen_12")
                if fk["classification"]!="PASS": raise ValueError("FK")
                STAGE="adapter"
                def adapter():
                    return h.native_adapter(b4.p1.setup_model(state["path"],xml),names,[names[i] for i in idx])
                hl,hr,t=h.sample(adapter(),poses)
                ll,rr,_=h.sample(adapter(),poses)
                delta=max(np.max(np.abs(hl-ll)),np.max(np.abs(hr-rr)))
                if delta>1e-6: raise ValueError("REPEAT")
                for p in range(12):
                    h.check_mapping(hl[p],hr[p],l[0,p],l[1,p],r[0,p],r[1,p],idx,rest)
        finally:
            xml.unlink(missing_ok=True)
    STAGE="moments"
    l,r,c=arrays["native"]
    unchanged(w,hr,r[1],rest)
    out={}
    for j,k in enumerate(b4.COORDINATES):
        ids=fixed[k] if k in b13.b10.KNEES else sorted(set(i for v in fixed.values() for i in v))
        m=[metrics(w,a[:,:,j],x[:,:,j],ids) for x in (b,r[1],hr)]
        row=replay["incremental"]["by_joint"][k]
        if abs(m[0]["selected"]-row["selected_fixed_force_abs_error_baseline_Nm_sum"])>1e-6 or abs(m[1]["selected"]-row["selected_fixed_force_abs_error_ablation_Nm_sum"])>1e-6:
            raise ValueError("WEIGHTED_REPLAY")
        old=reduction(m[0]["selected"],m[1]["selected"])
        new=reduction(m[0]["selected"],m[2]["selected"])
        if abs(old-row["selected_reduction_fraction"])>EPS: raise ValueError("REDUCTION_REPLAY")
        out[k]=dict(base=m[0],native=m[1],hybrid=m[2],native_reduction=old,hybrid_reduction=new,increment=new-old,net_regression_pass=regression(m[1],m[2]))
    screen=h.summarize(hl-l[0],hr-r[0],groups)
    gate=all(out[k]["hybrid_reduction"]>=.5 for k in b13.b10.KNEES)
    net=all(v["net_regression_pass"] for v in out.values())
    return dict(joints=out,geometry=screen,half_gate=gate,net_gate=net,geometry_gate=h.screen_pass(screen),repeat_delta=float(delta),fd=t,reference_fd_min=min(x[2] for x in arrays.values()),fk=fk,dynamic_go=False)

def main():
    try:
        def extension(*args):
            frozen=tuple(np.array(x,copy=True) for x in args[4])
            for x in frozen:x.setflags(write=False)
            def observe(*obs):
                result=observer(*obs,frozen)
                if any(not np.array_equal(x,y) for x,y in zip(frozen,args[4])):raise ValueError("WEIGHTS_MUTATED")
                return result
            return b13.extension(*args,observer=observe)
        r=b12.run(extension=extension)
        if r["status"]!="ROUTING_CANDIDATE_VALID_MEASURED":raise ValueError("BASE_STATUS")
        result=r["result"]["extension"]["fresh_state_comparison"]
        print("D4B17_FORCE_AGGREGATE",json.dumps(result,sort_keys=True,allow_nan=False))
        print("D4B17_FORCE_FINAL", "PASS" if all(result[k] for k in ("half_gate","net_gate","geometry_gate")) else "FAIL","no_dynamic_go")
        return 0
    except Exception as exc:
        print("D4B17_FORCE_FINAL",json.dumps(dict(status="ERROR",stage=STAGE,error_type=type(exc).__name__)))
        return 1
if __name__=="__main__":
    sys.exit(main())
