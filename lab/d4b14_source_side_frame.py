"""D4B14: verify source/compiled wrap frames; complete routes only."""
import copy
import functools
import json
import sys
import xml.etree.ElementTree as ET
import numpy as np
from lab import d4b13_residual_wrap_routing as b13
from lab import d4b12_source_range_routing as b12
from lab import d4b11_paired_wrap_sensitivity as b11
from lab import d4b10_wrap_ablation as b10
from lab import d4b9_top5_path_topology as b9
from lab import d4b4_static_joint_moments as b4

STAGE="replay"
TOL=1e-6
LOCAL_ANGLE=1e-4
WORLD_CENTER=.001
WORLD_ANGLE=np.deg2rad(.5)
QUADRANTS=("x","+x","-x","y","+y","-y","z","+z","-z")
class Blocked(ValueError):
    """Known unsupported representation; never publish identities."""

def vec(raw):
    a=np.asarray([float(x) for x in raw.split()],dtype=float)
    if a.shape!=(3,) or not np.all(np.isfinite(a)):
        raise Blocked("invalid_source_vector")
    return a

def angle(a,b):
    from scipy.spatial.transform import Rotation
    return float(Rotation.from_matrix(a.T@b).magnitude())

def selector(quadrant,radius,half_length=None):
    if quadrant not in QUADRANTS or not np.isfinite(radius) or radius<=0:
        raise Blocked("unsupported_quadrant_or_radius")
    i="xyz".index(quadrant[-1])
    extent=half_length if i==2 and half_length is not None else radius
    if not np.isfinite(extent) or extent<=0:
        raise Blocked("invalid_selector_extent")
    v=np.zeros(3)
    v[i]=(-1 if quadrant.startswith("-") else 1)*(extent+.001)
    return v

def local_geometry_gate(pos,rot,size,npos,nrot,nsize):
    if any(not np.all(np.isfinite(x)) for x in (pos,rot,size,npos,nrot,nsize)):
        raise Blocked("nonfinite_geometry")
    if np.max(np.abs(size-nsize))>TOL:
        raise Blocked("size_mismatch")
    if np.linalg.norm(pos-npos)>TOL:
        raise Blocked("local_center_mismatch")
    if angle(rot,nrot)>LOCAL_ANGLE:
        raise Blocked("local_orientation_mismatch")

def ground_geometry_gate(pos,rot,npos,nrot):
    if any(not np.all(np.isfinite(x)) for x in (pos,rot,npos,nrot)):
        raise Blocked("nonfinite_ground_geometry")
    if np.linalg.norm(pos-npos)>WORLD_CENTER:
        raise Blocked("ground_center_mismatch")
    if angle(rot,nrot)>WORLD_ANGLE:
        raise Blocked("ground_orientation_mismatch")

def owner(source,obj):
    parent={c:p for p in source.iter() for c in p}
    p=obj
    while p in parent:
        p=parent[p]
        if p.tag in ("Body","Ground"):
            return p.get("name") or ("ground" if p.tag=="Ground" else None)
        if p.tag in ("PhysicalOffsetFrame","OffsetFrame"):
            raise Blocked("unsupported_source_offset_frame")
    raise Blocked("missing_source_owner")

def verify_geom(source,obj,root,ctx):
    import mujoco
    from scipy.spatial.transform import Rotation
    original,state=ctx[:2]
    m,d=ctx[6:8]
    name=obj.get("name")+"_"+b12.WRAP_TYPES[obj.tag]
    body=owner(source,obj)
    if not body:
        raise Blocked("missing_source_owner")
    xml=[g for g in root.findall(".//worldbody//geom") if g.get("name")==name]
    if len(xml)!=1:
        raise Blocked("missing_native_geom")
    parents=[p for p in root.iter() if xml[0] in list(p)]
    if len(parents)!=1 or parents[0].tag!="body" or parents[0].get("name")!=body:
        raise Blocked("owner_mapping_mismatch")
    parent=parents[0]
    gid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,name)
    bid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,body)
    ground=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,"ground")
    if min(gid,bid,ground)<0 or int(m.geom_bodyid[gid])!=bid:
        raise Blocked("compiled_owner_mapping_mismatch")
    is_cylinder=obj.tag=="WrapCylinder"
    typ=mujoco.mjtGeom.mjGEOM_CYLINDER if is_cylinder else mujoco.mjtGeom.mjGEOM_SPHERE
    if int(m.geom_type[gid])!=int(typ) or xml[0].get("type")!=b12.WRAP_TYPES[obj.tag]:
        raise Blocked("geometry_type_mismatch")
    pos=vec(obj.findtext("translation") or "0 0 0")
    rot=Rotation.from_euler("XYZ",vec(obj.findtext("xyz_body_rotation") or "0 0 0")).as_matrix()
    radius=float(obj.findtext("radius"))
    half=float(obj.findtext("length"))/2 if is_cylinder else None
    size=np.array([radius,half] if is_cylinder else [radius])
    if np.any(size<=0):
        raise Blocked("invalid_source_size")
    npos=np.array(m.geom_pos[gid],dtype=float)
    nrot=Rotation.from_quat(np.roll(m.geom_quat[gid],-1)).as_matrix()
    nsize=np.array(m.geom_size[gid,:len(size)],dtype=float)
    local_geometry_gate(pos,rot,size,npos,nrot,nsize)
    for pose in b12.train_poses(ctx):
        b11.pose_lengths(ctx,pose)
        if body=="ground":
            bp=np.zeros(3);br=np.eye(3)
        else:
            t=original.getBodySet().get(body).getTransformInGround(state)
            bp=np.array([t.p().get(k) for k in range(3)])
            br=np.array([[t.R().get(i,j) for j in range(3)] for i in range(3)])
        gr=d.xmat[ground].reshape(3,3)
        gp=d.xpos[ground]
        center=gr.T@(d.geom_xpos[gid]-gp)
        orientation=gr.T@d.geom_xmat[gid].reshape(3,3)
        ground_geometry_gate(bp+br@pos,br@rot,center,orientation)
    return name,parent,body,npos,nrot,radius,half

def prepare(source,root,name,ctx,counts):
    muscles=[x for x in source.findall(".//Millard2012EquilibriumMuscle") if x.get("name")==name]
    if len(muscles)!=1:
        raise Blocked("source_muscle_mapping")
    gp=muscles[0].find("GeometryPath")
    if gp is None:
        raise Blocked("source_path_missing")
    route=b12.named_route(root,name)
    base=b13.route_spec(route)
    wraps=gp.findall(".//PathWrap")
    n=len(route.findall("site"))
    if n!=len(gp.findall(".//PathPoint")) or n<2 or not wraps:
        raise Blocked("unsupported_fixed_path")
    pending=[]
    seen=set()
    gap_sets=[]
    for wrap in wraps:
        objname=wrap.findtext("wrap_object")
        objs=[x for x in source.iter() if x.tag in b12.WRAP_TYPES and x.get("name")==objname]
        if len(objs)!=1 or not objname or objname in seen:
            raise Blocked("unsupported_source_mapping")
        seen.add(objname)
        obj=objs[0]
        geom,parent,body,pos,rot,radius,half=verify_geom(source,obj,root,ctx)
        counts["verified_wrap_objects"]+=1
        quadrant=(obj.findtext("quadrant") or "all").strip().lower()
        if quadrant!="all" and quadrant not in QUADRANTS:
            raise Blocked("unsupported_quadrant")
        side=geom+"_sidesite"
        refs=[x for x in base if x[1]==geom and x[2] is not None]
        if not refs:
            counts["absent_route_side_reference"]+=1
        all_sites=[x for x in root.findall(".//worldbody//site") if x.get("name")==side]
        if not all_sites:
            counts["absent_default_side_site"]+=1
        elif len(all_sites)!=1 or all_sites[0] not in list(parent):
            raise Blocked("existing_side_owner_mismatch")
        if quadrant!="all" and not refs and not all_sites:
            location=pos+rot@selector(quadrant,radius,half)
            ET.SubElement(parent,"site",name=side,pos=" ".join(format(x,".17g") for x in location),size=".0005")
            pending.append((side,body,location))
        gap_sets.append(b12.allowed_gaps(wrap.findtext("range",default="-1 -1"),n))
    if len(set(g for xs in gap_sets for g in xs))<len(wraps):
        raise Blocked("serial_wrap_capacity")
    _,options,kind,_=b13.alternatives(source,root,name)
    if kind!="complete":
        raise Blocked("serial_wrap_capacity" if kind=="lossy" else kind)
    if not options:
        raise Blocked("no_complete_alternative")
    return base,options,pending

def compiled_sites(ctx,pending):
    import mujoco
    m=ctx[6]
    for name,body,pos in pending:
        sid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_SITE,name)
        bid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,body)
        if min(sid,bid)<0 or int(m.site_bodyid[sid])!=bid or np.linalg.norm(m.site_pos[sid]-pos)>TOL:
            raise Blocked("compiled_selector_mismatch")

def replay_gate(r):
    expected={"residual_routes":4,"complete_routes":2,"lossy_routes":0,"candidate_attempts":8,"invalid_candidates":0,"complete_edits":2,"lossy_edits":0}
    if r["counts"]!=expected or r["unsupported"]!={"missing_side_mapping":2} or r["qualified"]:
        raise ValueError("D4B13_COUNTS_REPLAY")
    for k in b10.KNEES:
        row=r["incremental"]["by_joint"][k]
        if abs(row["actual_net_ablation_rms_Nm"]-35.169)>.02 or abs(row["selected_reduction_fraction"]-.447278)>.001:
            raise ValueError("D4B13_NUMERIC_REPLAY")

def qualify(cumulative,incremental,edited,length_ok):
    return bool(edited and length_ok and cumulative["bilateral_selected_reduction_at_least_half"] and
        all(incremental["by_joint"][k]["selected_reduction_fraction"]>0 and
            incremental["by_joint"][k]["actual_net_ablation_rms_Nm"]<=incremental["by_joint"][k]["actual_net_baseline_rms_Nm"]+1e-9 for k in b10.KNEES) and
        all(incremental["by_joint"][k]["actual_net_ablation_rms_Nm"]<=1.1*incremental["by_joint"][k]["actual_net_baseline_rms_Nm"]+1 for k in ("hip_flexion_l","hip_flexion_r")))

def extension(state,fixed,base_root,original_static,base12,base13,base_l,base_a,trial,setup,replay):
    global STAGE
    STAGE="d4b13_replay"
    replay_gate(replay)
    source=ET.parse(state["path"]).getroot()
    original=ET.parse(state["xml"]).getroot()
    union=sorted(set(int(i) for k in b10.KNEES for i in fixed[k]))
    residual=[i for i in union if b13.route_spec(b12.named_route(original,state["names"][i]))==b13.route_spec(b12.named_route(base_root,state["names"][i]))]
    if len(residual)!=2:
        raise ValueError("RESIDUAL_COUNT")
    ET.ElementTree(base_root).write(trial,encoding="utf-8",xml_declaration=True)
    ctx=b4.p1.setup_model(state["path"],trial)
    if b9.runtime_muscle_names(ctx)!=state["names"]:
        raise ValueError("BASE13_NAMES")
    final=copy.deepcopy(base_root)
    counts={"residual_routes":2,"verified_wrap_objects":0,"absent_route_side_reference":0,"absent_default_side_site":0,
            "eligible_routes":0,"candidate_attempts":0,"invalid_candidates":0,"edited_routes":0,"added_sites":0}
    blocked={}
    train_nf,train_rs,train_rm=state["train"]
    committed_sites=[]
    STAGE="frame_and_candidate_selection"
    for i in residual:
        name=state["names"][i]
        k=next(k for k in b10.KNEES if i in fixed[k])
        j=b4.COORDINATES.index(k)
        draft=copy.deepcopy(final)
        try:
            baseline,options,pending=prepare(source,draft,name,ctx,counts)
        except Blocked as exc:
            reason=str(exc)
            blocked[reason]=blocked.get(reason,0)+1
            continue
        counts["eligible_routes"]+=1
        l,a=b12.train_geometry(ctx,i,j)
        if max(np.max(np.abs(a[:,0]-train_rs[:,i,j])),np.max(np.abs(a[:,1]-train_rm[:,i,j])))>TOL:
            raise ValueError("RESIDUAL_TRAIN_REPLAY")
        w=train_nf[3,:,i]
        orig_score=b12.score(l,a,w)
        best=orig_score
        chosen=None
        for spec in options:
            counts["candidate_attempts"]+=1
            candidate=copy.deepcopy(draft)
            b13.apply(candidate,name,spec)
            ET.ElementTree(candidate).write(trial,encoding="utf-8",xml_declaration=True)
            try:
                c=b4.p1.setup_model(state["path"],trial)
                if b9.runtime_muscle_names(c)!=state["names"]:
                    raise ValueError("CANDIDATE_NAMES")
                compiled_sites(c,pending)
                cl,ca=b12.train_geometry(c,i,j)
                if max(np.max(np.abs(cl[:,0]-l[:,0])),np.max(np.abs(ca[:,0]-a[:,0])))>TOL:
                    raise ValueError("SOURCE_REPLAY")
                s=b12.score(cl,ca,w)
            except Exception:
                counts["invalid_candidates"]+=1
                continue
            if b12.accept_score(s,best,orig_score):
                chosen=candidate
                best=s
        if chosen is not None:
            final=chosen
            committed_sites.extend(pending)
            counts["edited_routes"]+=1
            counts["added_sites"]+=len(pending)
    STAGE="assessment"
    if counts["edited_routes"]:
        ET.ElementTree(final).write(trial,encoding="utf-8",xml_declaration=True)
        c,aids,fmax=setup(state["path"],trial)
        if b9.runtime_muscle_names(c)!=state["names"]:
            raise ValueError("FINAL_NAMES")
        compiled_sites(c,committed_sites)
        lengths,arms,_=b11.measure(c)
        variant=b12.measure_static(c,aids,fmax)
        if max(np.max(np.abs(arms[0]-variant[2])),np.max(np.abs(arms[1]-variant[3])))>TOL:
            raise ValueError("FINAL_GEOMETRY_REPLAY")
    else:
        lengths,arms=base_l,base_a
        variant=base13
    rest=[i for i in range(80) if i not in residual]
    invariant_l=float(np.max(np.abs(lengths[1,:,rest]-base_l[1,:,rest])))
    invariant_a=float(np.max(np.abs(arms[1,:,rest,:]-base_a[1,:,rest,:])))
    if max(invariant_l,invariant_a,np.max(np.abs(lengths[0]-base_l[0])))>TOL:
        raise ValueError("GEOMETRY_INVARIANCE")
    incremental=b10.compare(base13,variant,fixed)
    cumulative=b10.compare(base12,variant,fixed)
    total=b10.compare(original_static,variant,fixed)
    length={}
    for k in b10.KNEES:
        ids=list(fixed[k])
        old=float(np.sqrt(np.mean((base_l[1][:,ids]-base_l[0][:,ids])**2)))
        new=float(np.sqrt(np.mean((lengths[1][:,ids]-lengths[0][:,ids])**2)))
        length[k]={"d4b13_rms_m":old,"d4b14_rms_m":new}
    length_ok=all(x["d4b14_rms_m"]<=x["d4b13_rms_m"]+TOL for x in length.values())
    qualified=qualify(cumulative,incremental,counts["edited_routes"],length_ok)
    return dict(counts=counts,blocked=blocked,incremental_vs_d4b13=incremental,cumulative_vs_d4b12=cumulative,
        total_vs_original=total,length_rms=length,length_gate=length_ok,qualified=qualified,
        candidate_class="QUALIFIED_COMPLETE_EDITS" if qualified else "NO_QUALIFIED_CANDIDATE",
        unaffected_length_max_abs_delta_m=invariant_l,unaffected_arm_max_abs_delta_m=invariant_a,d4b13_replayed=True)

def main():
    try:
        r=b12.run(extension=functools.partial(b13.extension,extension=extension))
        result=dict(status="SIDE_FRAME_VALID_MEASURED",comparison=r["result"]["extension"]["extension"],
            actual_converter_corrected=False,independent_converter_fit_holdout=False,clinical_or_wearable_go=False)
        payload=json.dumps(result,sort_keys=True,allow_nan=False)
    except Exception as exc:
        print("D4B14_SIDE_FINAL",json.dumps(dict(status="ERROR",stage=STAGE,baseline_stage=b12.STAGE,residual_stage=b13.STAGE,error_type=type(exc).__name__)))
        return 1
    print("D4B14_SIDE_AGGREGATE",payload)
    print("D4B14_SIDE_FINAL",result["status"],"converter_corrected=false")
    return 0
if __name__=="__main__":
    sys.exit(main())
