"""D4B12 source-range constrained native routing candidate, no final repair claim."""
import copy
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import numpy as np
from lab import d4b4_static_joint_moments as b4
from lab import d4b6_torque_error_attribution as b6
from lab import d4b8_frozen_top5_holdout as b8
from lab import d4b9_top5_path_topology as b9
from lab import d4b10_wrap_ablation as b10
from lab import d4b11_paired_wrap_sensitivity as b11

STAGE="baseline"
TOL=1e-6
WRAP_TYPES={"WrapCylinder":"cylinder","WrapSphere":"sphere"}

def allowed_gaps(raw,n):
    if n<2:
        raise ValueError("TOO_FEW_SITES")
    parts=raw.split()
    if len(parts)!=2:
        raise ValueError("BAD_SOURCE_RANGE")
    lo,hi=map(int,parts)
    lo=1 if lo==-1 else lo
    hi=n if hi==-1 else hi
    if not 1<=lo<hi<=n:
        raise ValueError("SOURCE_RANGE_OUTSIDE_SITES")
    return list(range(lo,hi))

def named_route(root,name):
    nodes=[x for x in root.findall("./tendon/spatial") if x.get("name")==name+"_tendon"]
    if len(nodes)!=1:
        raise ValueError("NATIVE_ROUTE_NAME")
    return nodes[0]

def candidate_specs(source,root,name):
    muscle=[x for x in source.findall(".//Millard2012EquilibriumMuscle") if x.get("name")==name]
    if len(muscle)!=1:
        raise ValueError("SOURCE_NAME")
    gp=muscle[0].find("GeometryPath")
    if gp is None:
        raise ValueError("NO_GEOMETRY_PATH")
    route=named_route(root,name)
    wraps=gp.findall(".//PathWrap")
    geoms=route.findall("geom")
    sites=route.findall("site")
    if len(wraps)!=1 or len(geoms)!=1:
        return None,[],"multi_or_missing_wrap"
    if (len(sites)!=len(gp.findall(".//PathPoint")) or
        len(sites)<2 or any(x.tag not in ("site","geom") for x in route)):
        return None,[],"unsupported_site_topology"
    objname=wraps[0].findtext("wrap_object")
    objs=[x for x in source.iter() if x.tag in WRAP_TYPES and x.get("name")==objname]
    if len(objs)!=1 or not objname:
        return None,[],"unsupported_source_object"
    g=geoms[0]
    obj=objs[0]
    if g.get("geom")!=objname+"_"+WRAP_TYPES[obj.tag]:
        return None,[],"native_object_mapping"
    geometry=[x for x in root.findall(".//worldbody//geom") if x.get("name")==g.get("geom")]
    if len(geometry)!=1:
        return None,[],"native_object_definition"
    gaps=allowed_gaps(wraps[0].findtext("range",default="-1 -1"),len(sites))
    oldgap=list(route).index(g)
    oldside=g.get("sidesite")
    baseline=(oldgap,oldside)
    if not 1<=oldgap<len(sites):
        raise ValueError("NATIVE_GAP")
    choices=[oldside]
    quadrant=(obj.findtext("quadrant") or "all").strip().lower()
    if quadrant=="all":
        if oldside is not None:
            choices.append(None)
    elif quadrant in ("x","+x","-x","y","+y","-y","z","+z","-z"):
        side=g.get("geom")+"_sidesite"
        parents=[p for p in root.iter() if geometry[0] in list(p)]
        if len(parents)==1 and any(x.get("name")==side for x in parents[0].findall("site")) and side!=oldside:
            choices.append(side)
    # Baseline always preserved; alternatives must stay in declared range.
    options=[(gap,side) for gap in gaps for side in choices if (gap,side)!=baseline]
    return baseline,options,"eligible"

def apply_spec(root,name,spec):
    route=named_route(root,name)
    geoms=route.findall("geom")
    if len(geoms)!=1:
        raise ValueError("NOT_SINGLE_GEOM")
    gap,side=spec
    g=geoms[0]
    route.remove(g)
    if not 1<=gap<len(route) or any(x.tag!="site" for x in route):
        raise ValueError("BAD_GAP")
    if side is None:
        g.attrib.pop("sidesite",None)
    else:
        g.set("sidesite",side)
    route.insert(gap,g)

def train_poses(context):
    for knees,hips in zip(b8.p0.EXTRA_KNEES,b8.p0.EXTRA_HIPS):
        p=dict(context[4])
        p.update(zip(("knee_angle_r","knee_angle_l"),knees))
        p.update(zip(("hip_flexion_r","hip_flexion_l"),hips))
        yield p

def train_geometry(context,i,j):
    lengths=[];arms=[]
    for p in train_poses(context):
        lengths.append(np.asarray(b11.pose_lengths(context,p))[:,i])
        estimates=[]
        coord=b4.COORDINATES[j]
        for h in (b4.FD_H,b4.FD_10H):
            plus=dict(p);minus=dict(p)
            plus[coord]+=h;minus[coord]-=h
            x=np.asarray(b11.pose_lengths(context,plus))[:,i]
            y=np.asarray(b11.pose_lengths(context,minus))[:,i]
            estimates.append(-(x-y)/(2*h))
        if np.max(np.abs(estimates[0]-estimates[1]))>TOL:
            raise ValueError("TRAIN_FD")
        arms.append(estimates[0])
    l=np.asarray(lengths);a=np.asarray(arms)
    if l.shape!=(2,2) or a.shape!=l.shape or not np.all(np.isfinite(l)) or not np.all(np.isfinite(a)):
        raise ValueError("TRAIN_SHAPE")
    return l,a

def score(lengths,arms,weights):
    if lengths.shape!=(2,2) or arms.shape!=(2,2) or weights.shape!=(2,) or np.any(weights<0):
        raise ValueError("SCORE_SHAPE")
    if any(not np.all(np.isfinite(x)) for x in (lengths,arms,weights)):
        raise ValueError("SCORE_NONFINITE")
    return float(np.sum(weights*np.abs(arms[:,1]-arms[:,0]))),float(np.sqrt(np.mean((lengths[:,1]-lengths[:,0])**2)))

def accept_score(candidate,best,original):
    return candidate[0]<best[0]-1e-6 and candidate[1]<=original[1]+TOL

def measure_static(context,aids,fmax):
    tensors=[]
    for knees,hips in b8.validate_heldout_pose_grid():
        cap={}
        def summarize(s,n,a,b,a10,b10h,cohort):
            r=b6.summarize_attribution(s,n,a,b,a10,b10h,cohort)
            cap["arrays"]=tuple(np.asarray(x).copy() for x in (s,n,a,b))
            return r
        r=b4.measure_cohort(context,aids,fmax,knees,hips,"highflex_grid",summarizer=summarize)
        if r["status"]!=b6.STATUS or r["poses"]!=4 or r["source_equilibrium_failures"]!=0:
            raise ValueError("VARIANT_STATIC_GATE")
        tensors.append(cap["arrays"])
    return tuple(np.concatenate([row[i] for row in tensors],axis=1 if i<2 else 0) for i in range(4))

def qualify(result,edited,length_ok):
    joints=result["by_joint"]
    knee=all(joints[k]["actual_net_ablation_rms_Nm"]<=joints[k]["actual_net_baseline_rms_Nm"]+1e-9 for k in b10.KNEES)
    hip=all(joints[k]["actual_net_ablation_rms_Nm"]<=1.1*joints[k]["actual_net_baseline_rms_Nm"]+1 for k in ("hip_flexion_r","hip_flexion_l"))
    return bool(edited and length_ok and knee and hip and result["bilateral_selected_reduction_at_least_half"])

def run(extension=None):
    global STAGE
    setup=b4.setup_full_model
    choose=b8.fixed_top5_from_training
    held=b8.holdout_metrics
    state={}
    def capture_setup(path,xml):
        ctx,aids,fmax=setup(path,xml)
        state.update(path=Path(path),xml=Path(xml),context=ctx,names=b9.runtime_muscle_names(ctx))
        return ctx,aids,fmax
    def capture_choose(sf,nf,rs,rm):
        ids=choose(sf,nf,rs,rm)
        state["train"]=tuple(np.asarray(x).copy() for x in (nf,rs,rm))
        return ids
    def capture_hold(sf,nf,rs,rm,fixed,cohort):
        global STAGE
        r=held(sf,nf,rs,rm,fixed,cohort)
        if cohort!="all_12_states":
            return r
        STAGE="candidate_selection"
        union=sorted(set(int(i) for k in b10.KNEES for i in fixed[k]))
        if len(union)!=10:
            raise ValueError("FROZEN_UNION")
        orig=ET.parse(state["xml"]).getroot()
        source=ET.parse(state["path"]).getroot()
        combined=copy.deepcopy(orig)
        train_nf,train_rs,train_rm=state["train"]
        ctx=state["context"]
        counts={"eligible_routes":0,"candidate_attempts":0,"invalid_candidates":0,"edited_routes":0,"gap_changes":0,"sidesite_changes":0}
        unsupported={}
        trial=state["xml"].with_name("d4b12_transient_candidate.xml")
        try:
            for i in union:
                name=state["names"][i]
                k=next(k for k in b10.KNEES if i in fixed[k])
                j=b4.COORDINATES.index(k)
                baseline,options,reason=candidate_specs(source,orig,name)
                if baseline is None:
                    unsupported[reason]=unsupported.get(reason,0)+1
                    continue
                counts["eligible_routes"]+=1
                if not options:
                    continue
                l,a=train_geometry(ctx,i,j)
                if max(np.max(np.abs(a[:,0]-train_rs[:,i,j])),np.max(np.abs(a[:,1]-train_rm[:,i,j])))>TOL:
                    raise ValueError("TRAIN_BASELINE_REPLAY")
                w=train_nf[3,:,i]
                original_score=score(l,a,w)
                best=original_score
                selected=baseline
                for spec in options:
                    counts["candidate_attempts"]+=1
                    candidate=copy.deepcopy(orig)
                    apply_spec(candidate,name,spec)
                    ET.ElementTree(candidate).write(trial,encoding="utf-8",xml_declaration=True)
                    try:
                        c=b4.p1.setup_model(state["path"],trial)
                        if b9.runtime_muscle_names(c)!=state["names"]:
                            raise ValueError("CANDIDATE_NAMES")
                        cl,ca=train_geometry(c,i,j)
                        if max(np.max(np.abs(cl[:,0]-l[:,0])),np.max(np.abs(ca[:,0]-a[:,0])))>TOL:
                            raise ValueError("TRAIN_SOURCE_REPLAY")
                        s=score(cl,ca,w)
                    except Exception:
                        counts["invalid_candidates"]+=1
                        continue
                    if accept_score(s,best,original_score):
                        selected=spec
                        best=s
                if selected!=baseline:
                    apply_spec(combined,name,selected)
                    counts["edited_routes"]+=1
                    counts["gap_changes"]+=int(selected[0]!=baseline[0])
                    counts["sidesite_changes"]+=int(selected[1]!=baseline[1])
            STAGE="heldout_geometry"
            base_static=(sf,nf,rs,rm)
            base_l,base_a,_=b11.measure(ctx)
            if max(np.max(np.abs(base_a[0]-rs)),np.max(np.abs(base_a[1]-rm)))>TOL:
                raise ValueError("BASE_GEOMETRY_REPLAY")
            if counts["edited_routes"]:
                ET.ElementTree(combined).write(trial,encoding="utf-8",xml_declaration=True)
                c,aids,fmax=setup(state["path"],trial)
                if b9.runtime_muscle_names(c)!=state["names"]:
                    raise ValueError("VARIANT_NAMES")
                var_l,var_a,_=b11.measure(c)
                STAGE="heldout_static"
                variant=measure_static(c,aids,fmax)
                if max(np.max(np.abs(var_a[0]-variant[2])),np.max(np.abs(var_a[1]-variant[3])))>TOL:
                    raise ValueError("VARIANT_GEOMETRY_REPLAY")
            else:
                var_l,var_a=base_l,base_a
                variant=base_static
            rest=[i for i in range(80) if i not in union]
            if np.max(np.abs(var_l[0]-base_l[0]))>TOL or np.max(np.abs(var_l[1,:,rest]-base_l[1,:,rest]))>TOL:
                raise ValueError("LENGTH_INVARIANCE")
            STAGE="qualification"
            result=b10.compare(base_static,variant,fixed)
            lengths={}
            for k in b10.KNEES:
                ids=list(fixed[k])
                old=float(np.sqrt(np.mean((base_l[1][:,ids]-base_l[0][:,ids])**2)))
                new=float(np.sqrt(np.mean((var_l[1][:,ids]-var_l[0][:,ids])**2)))
                lengths[k]={"baseline_rms_m":old,"candidate_rms_m":new}
            length_ok=all(x["candidate_rms_m"]<=x["baseline_rms_m"]+TOL for x in lengths.values())
            state["result"]=dict(counts=counts,unsupported=unsupported,comparison=result,selected_length_rms=lengths,
                selected_length_gate=length_ok,candidate_qualified=qualify(result,counts["edited_routes"],length_ok),
                unselected_length_max_abs_delta_m=float(np.max(np.abs(var_l[1,:,rest]-base_l[1,:,rest]))))
            if extension is not None:
                state["result"]["extension"]=extension(state,fixed,combined,base_static,variant,var_l,var_a,trial,setup)
        finally:
            trial.unlink(missing_ok=True)
        return r
    b4.setup_full_model=capture_setup
    b8.fixed_top5_from_training=capture_choose
    b8.holdout_metrics=capture_hold
    try:
        baseline=b9.run()
    finally:
        b4.setup_full_model=setup
        b8.fixed_top5_from_training=choose
        b8.holdout_metrics=held
    if baseline["status"]!=b9.STATUS or "result" not in state:
        raise ValueError("BASELINE_MISSING")
    return dict(status="ROUTING_CANDIDATE_VALID_MEASURED",result=state["result"],
                actual_converter_corrected=False,independent_converter_fit_holdout=False,clinical_or_wearable_go=False)

def main():
    try:
        result=run()
        payload=json.dumps(result,sort_keys=True,allow_nan=False)
    except Exception as exc:
        print("D4B12_ROUTING_FINAL",json.dumps(dict(status="ERROR",stage=STAGE,error_type=type(exc).__name__)))
        return 1
    print("D4B12_ROUTING_AGGREGATE",payload)
    print("D4B12_ROUTING_FINAL",result["status"],"converter_corrected=false")
    return 0

if __name__=="__main__":
    sys.exit(main())
