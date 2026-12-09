"""D4B13: residual route candidates; distinguish complete vs lossy mapping."""
import copy
import itertools
import json
import sys
import xml.etree.ElementTree as ET
import numpy as np
from lab import d4b12_source_range_routing as b12
from lab import d4b11_paired_wrap_sensitivity as b11
from lab import d4b10_wrap_ablation as b10
from lab import d4b9_top5_path_topology as b9
from lab import d4b4_static_joint_moments as b4

STAGE="d4b12_replay"
TOL=b12.TOL
LIMIT=128

def route_spec(route):
    gap=0
    out=[]
    for node in route:
        if node.tag=="site":
            gap+=1
        elif node.tag=="geom" and set(node.attrib)<= {"geom","sidesite"} and node.get("geom"):
            out.append((gap,node.get("geom"),node.get("sidesite")))
        else:
            raise ValueError("UNSUPPORTED_ROUTE_ENTRY")
    if any(not 1<=g<gap for g,_,_ in out) or len({x[0] for x in out})!=len(out):
        raise ValueError("UNSUPPORTED_NATIVE_GAPS")
    return tuple(out)

def alternatives(source,root,name):
    matches=[x for x in source.findall(".//Millard2012EquilibriumMuscle") if x.get("name")==name]
    if len(matches)!=1:
        raise ValueError("SOURCE_NAME")
    gp=matches[0].find("GeometryPath")
    if gp is None:
        raise ValueError("SOURCE_GEOMETRY")
    route=b12.named_route(root,name)
    base=route_spec(route)
    sites=route.findall("site")
    wraps=gp.findall(".//PathWrap")
    if len(sites)!=len(gp.findall(".//PathPoint")) or not wraps or len(sites)<2:
        return base,[],"unsupported_topology",len(wraps)
    groups=[]
    names=set()
    for wrap in wraps:
        objname=wrap.findtext("wrap_object")
        objs=[x for x in source.iter() if x.tag in b12.WRAP_TYPES and x.get("name")==objname]
        if len(objs)!=1 or not objname or objname in names:
            return base,[],"unsupported_source_mapping",len(wraps)
        names.add(objname)
        obj=objs[0]
        geom=objname+"_"+b12.WRAP_TYPES[obj.tag]
        nodes=[x for x in root.findall(".//worldbody//geom") if x.get("name")==geom]
        if len(nodes)!=1:
            return base,[],"missing_native_geom",len(wraps)
        sides=list(dict.fromkeys(x[2] for x in base if x[1]==geom))
        quadrant=(obj.findtext("quadrant") or "all").strip().lower()
        if quadrant=="all":
            if None not in sides:
                sides.append(None)
        elif quadrant in ("x","+x","-x","y","+y","-y","z","+z","-z"):
            parents=[p for p in root.iter() if nodes[0] in list(p)]
            side=geom+"_sidesite"
            if len(parents)==1 and any(x.get("name")==side for x in parents[0].findall("site")) and side not in sides:
                sides.append(side)
        else:
            return base,[],"unsupported_quadrant",len(wraps)
        if not sides:
            return base,[],"missing_side_mapping",len(wraps)
        gaps=b12.allowed_gaps(wrap.findtext("range",default="-1 -1"),len(sites))
        groups.append([(g,geom,s) for g in gaps for s in sides])
    # No invented intermediate site. Preserve source declaration order for a complete mapping.
    gap_union={x[0] for group in groups for x in group}
    lossy=len(gap_union)<len(groups)
    n=1
    for group in groups:
        n*=len(group)
    if (sum(map(len,groups)) if lossy else n)>LIMIT:
        return base,[],"candidate_bound_exceeded",len(wraps)
    if lossy:
        options=[(x,) for group in groups for x in group]
    else:
        options=[tuple(xs) for xs in itertools.product(*groups) if all(xs[i][0]<xs[i+1][0] for i in range(len(xs)-1))]
    if not options:
        return base,[],"range_order_conflict",len(wraps)
    return base,[x for x in dict.fromkeys(options) if x!=base],("lossy" if lossy else "complete"),len(wraps)

def apply(root,name,spec):
    route=b12.named_route(root,name)
    for node in list(route):
        if node.tag=="geom":
            route.remove(node)
    if any(x.tag!="site" for x in route):
        raise ValueError("UNSUPPORTED_FIXED_ROUTE")
    n=len(route)
    gaps=[x[0] for x in spec]
    if not gaps or gaps!=sorted(set(gaps)) or not all(1<=x<n for x in gaps):
        raise ValueError("INVALID_CANDIDATE_GAPS")
    for offset,(gap,geom,side) in enumerate(spec):
        attrib={"geom":geom}
        if side is not None:
            attrib["sidesite"]=side
        route.insert(gap+offset,ET.Element("geom",attrib))

def replay_gate(r):
    expected={"eligible_routes":6,"edited_routes":6,"candidate_attempts":18,"invalid_candidates":0,"gap_changes":6,"sidesite_changes":0}
    if r["counts"]!=expected or r["unsupported"]!={"multi_or_missing_wrap":4} or not r["candidate_qualified"]:
        raise ValueError("D4B12_COUNT_REPLAY")
    for k in b10.KNEES:
        row=r["comparison"]["by_joint"][k]
        if abs(row["actual_net_ablation_rms_Nm"]-51.524)>0.02 or abs(row["selected_reduction_fraction"]-.634966)>.001:
            raise ValueError("D4B12_NUMERIC_REPLAY")

def extension(state,fixed,combined,base_static,base12,base_l,base_a,trial,setup,extension=None):
    global STAGE
    STAGE="d4b12_gate"
    replay_gate(state["result"])
    original=ET.parse(state["xml"]).getroot()
    source=ET.parse(state["path"]).getroot()
    union=sorted(set(int(i) for k in b10.KNEES for i in fixed[k]))
    changed=[i for i in union if route_spec(b12.named_route(original,state["names"][i]))!=route_spec(b12.named_route(combined,state["names"][i]))]
    residual=[i for i in union if i not in changed]
    if len(changed)!=6 or len(residual)!=4:
        raise ValueError("D4B12_EDIT_REPLAY")
    # Capture baseline context before overwriting transient XML.
    ctx=b4.p1.setup_model(state["path"],trial)
    if b9.runtime_muscle_names(ctx)!=state["names"]:
        raise ValueError("D4B12_NAME_REPLAY")
    train_nf,train_rs,train_rm=state["train"]
    final=copy.deepcopy(combined)
    counts={"residual_routes":4,"complete_routes":0,"lossy_routes":0,"candidate_attempts":0,
            "invalid_candidates":0,"complete_edits":0,"lossy_edits":0}
    unsupported={}
    STAGE="residual_candidate_selection"
    for i in residual:
        name=state["names"][i]
        k=next(k for k in b10.KNEES if i in fixed[k])
        j=b4.COORDINATES.index(k)
        baseline,options,kind,nwrap=alternatives(source,combined,name)
        if kind not in ("complete","lossy"):
            unsupported[kind]=unsupported.get(kind,0)+1
            continue
        counts[kind+"_routes"]+=1
        if not options:
            continue
        l,a=b12.train_geometry(ctx,i,j)
        if max(np.max(np.abs(a[:,0]-train_rs[:,i,j])),np.max(np.abs(a[:,1]-train_rm[:,i,j])))>TOL:
            raise ValueError("RESIDUAL_TRAIN_REPLAY")
        w=train_nf[3,:,i]
        orig_score=b12.score(l,a,w)
        best=orig_score
        chosen=baseline
        for spec in options:
            counts["candidate_attempts"]+=1
            candidate=copy.deepcopy(combined)
            apply(candidate,name,spec)
            ET.ElementTree(candidate).write(trial,encoding="utf-8",xml_declaration=True)
            try:
                c=b4.p1.setup_model(state["path"],trial)
                if b9.runtime_muscle_names(c)!=state["names"]:
                    raise ValueError("CANDIDATE_NAMES")
                cl,ca=b12.train_geometry(c,i,j)
                if max(np.max(np.abs(cl[:,0]-l[:,0])),np.max(np.abs(ca[:,0]-a[:,0])))>TOL:
                    raise ValueError("SOURCE_REPLAY")
                s=b12.score(cl,ca,w)
            except Exception:
                counts["invalid_candidates"]+=1
                continue
            if b12.accept_score(s,best,orig_score):
                chosen=spec
                best=s
        if chosen!=baseline:
            apply(final,name,chosen)
            counts[kind+"_edits"]+=1
    edited=counts["complete_edits"]+counts["lossy_edits"]
    STAGE="residual_assessment"
    if edited:
        ET.ElementTree(final).write(trial,encoding="utf-8",xml_declaration=True)
        c,aids,fmax=setup(state["path"],trial)
        if b9.runtime_muscle_names(c)!=state["names"]:
            raise ValueError("VARIANT_NAMES")
        lengths,arms,_=b11.measure(c)
        variant=b12.measure_static(c,aids,fmax)
        if max(np.max(np.abs(arms[0]-variant[2])),np.max(np.abs(arms[1]-variant[3])))>TOL:
            raise ValueError("VARIANT_GEOMETRY_REPLAY")
    else:
        lengths,arms=base_l,base_a
        variant=base12
    rest=[i for i in range(80) if i not in residual]
    invariant_l=float(np.max(np.abs(lengths[1,:,rest]-base_l[1,:,rest])))
    invariant_a=float(np.max(np.abs(arms[1,:,rest,:]-base_a[1,:,rest,:])))
    if max(invariant_l,invariant_a,np.max(np.abs(lengths[0]-base_l[0])))>TOL:
        raise ValueError("PRIOR_EDITS_OR_OTHER_GEOMETRY_CHANGED")
    incremental=b10.compare(base12,variant,fixed)
    total=b10.compare(base_static,variant,fixed)
    length={}
    for k in b10.KNEES:
        ids=list(fixed[k])
        old=float(np.sqrt(np.mean((base_l[1][:,ids]-base_l[0][:,ids])**2)))
        new=float(np.sqrt(np.mean((lengths[1][:,ids]-lengths[0][:,ids])**2)))
        length[k]={"d4b12_rms_m":old,"d4b13_rms_m":new}
    length_ok=all(x["d4b13_rms_m"]<=x["d4b12_rms_m"]+TOL for x in length.values())
    qualified=b12.qualify(incremental,edited,length_ok)
    result=dict(counts=counts,unsupported=unsupported,incremental=incremental,total_vs_original=total,
                length_rms=length,length_gate=length_ok,qualified=qualified,
                candidate_class=("QUALIFIED_LOSSY_APPROXIMATION" if counts["lossy_edits"] else "QUALIFIED_COMPLETE_EDITS") if qualified else "NO_QUALIFIED_CANDIDATE",
                unedited_76_or_more_length_max_abs_delta_m=invariant_l,
                unedited_76_or_more_arm_max_abs_delta_m=invariant_a,
                d4b12_replayed=True)
    if extension is not None:
        result["extension"]=extension(state,fixed,final,base_static,base12,variant,lengths,arms,trial,setup,result)
    return result

def main():
    try:
        r=b12.run(extension=extension)
        if r["status"]!="ROUTING_CANDIDATE_VALID_MEASURED":
            raise ValueError("D4B12_STATUS")
        result=dict(status="RESIDUAL_ROUTING_VALID_MEASURED",comparison=r["result"]["extension"],
                    actual_converter_corrected=False,independent_converter_fit_holdout=False,clinical_or_wearable_go=False)
        payload=json.dumps(result,sort_keys=True,allow_nan=False)
    except Exception as exc:
        print("D4B13_ROUTING_FINAL",json.dumps(dict(status="ERROR",stage=STAGE,baseline_stage=b12.STAGE,error_type=type(exc).__name__)))
        return 1
    print("D4B13_ROUTING_AGGREGATE",payload)
    print("D4B13_ROUTING_FINAL",result["status"],"converter_corrected=false")
    return 0
if __name__=="__main__":
    sys.exit(main())
