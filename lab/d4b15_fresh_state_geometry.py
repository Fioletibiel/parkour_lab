"""Fresh synthetic state comparison; frozen D4B12/D4B13 replay, no new fitting.

All native models and arrays stay temporary. Output is aggregate only.
"""
import json
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
from lab import d4b4_static_joint_moments as b4
from lab import d4b11_paired_wrap_sensitivity as b11
from lab import d4b12_source_range_routing as b12
from lab import d4b13_residual_wrap_routing as b13

COORDS = ("hip_flexion_l", "hip_flexion_r", "knee_angle_l", "knee_angle_r")
START = (1.42, 1.38, 2.26, 2.22)
END = (0.91, 0.94, 1.99, 2.02)
N = 21
LIMIT = .005
TOL = 1e-6
STAGE = "preflight"


def fresh_poses(defaults):
    return [dict(defaults, **dict(zip(COORDS, (1-t)*np.array(START)+t*np.array(END))))
            for t in np.linspace(0., 1., N)]


def check_novel(poses, previous):
    if len(poses) != N or any(not np.all(np.isfinite(list(p.values()))) for p in poses):
        raise ValueError("FRESH_INPUTS")
    vectors = np.array([[p[k] for k in COORDS] for p in poses])
    if len(set(map(tuple, vectors))) != N:
        raise ValueError("DUPLICATE_STATES")
    # These four inputs differ even before applying deterministic couplers.
    for p in previous:
        if np.any(np.max(np.abs(vectors-np.array([p[k] for k in COORDS])), axis=1) <= 1e-10):
            raise ValueError("POSE_OVERLAP")


def metric(error):
    x = np.asarray(error, dtype=float)
    if x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("INVALID_ERROR_ARRAY")
    return dict(max_abs_mm=float(1000*np.max(np.abs(x))),
                rms_mm=float(1000*np.sqrt(np.mean(x*x))),
                samples=int(x.size),
                samples_over_5mm=int(np.count_nonzero(np.abs(x)>LIMIT)),
                distinct_pairs_over_5mm=int(np.count_nonzero(np.max(np.abs(x), axis=0)>LIMIT)))


def groups_from_routes(state, fixed, final):
    original=ET.parse(state["xml"]).getroot()
    selected=sorted(set(int(i) for k in b13.b10.KNEES for i in fixed[k]))
    changed=[i for i in selected if b13.route_spec(b12.named_route(original,state["names"][i]))
             !=b13.route_spec(b12.named_route(final,state["names"][i]))]
    residual=[i for i in selected if i not in changed]
    others=[i for i in range(80) if i not in selected]
    if (len(residual),len(changed),len(others))!=(2,8,70):
        raise ValueError("FROZEN_ROUTE_GROUPS")
    return dict(unresolved_two=residual,other_selected=changed,remaining=others)


def replay_gate(result):
    expected=dict(residual_routes=4,complete_routes=2,lossy_routes=0,
                  candidate_attempts=8,invalid_candidates=0,complete_edits=2,lossy_edits=0)
    if result["counts"]!=expected or result["unsupported"]!={"missing_side_mapping":2} or result["qualified"]:
        raise ValueError("D4B13_COUNT_REPLAY")
    for k in b13.b10.KNEES:
        row=result["incremental"]["by_joint"][k]
        if abs(row["selected_reduction_fraction"]-.447278)>.001 or abs(row["actual_net_ablation_rms_Nm"]-35.169)>.05:
            raise ValueError("D4B13_NUMERIC_REPLAY")


def observe(context, values):
    import opensim
    from osim2mujoco.checks import mujoco_compare as mc
    original,state,coords,names,defaults,muscles,native,data,direct,driven,couplers,tids,n_eq=context
    vals=dict(values)
    start=time.perf_counter()
    for dep,ind,cc in couplers:
        v=opensim.Vector(len(ind),0.)
        for k,name in enumerate(ind):
            v.set(k,vals[name])
        vals[dep]=b4.finite_number(cc.getFunction().calcValue(v),"SOURCE_COUPLING")
    for name in names:
        c=coords[name]
        if name in COORDS and (vals[name]<c.getRangeMin()-1e-10 or vals[name]>c.getRangeMax()+1e-10):
            raise ValueError("SOURCE_RANGE")
        if c.getLocked(state):
            if abs(c.getValue(state)-vals[name])>1e-10:
                raise ValueError("LOCKED_COORD")
        else:
            c.setValue(state,vals[name],False)
    original.realizePosition(state)
    eq=state.getQErr()
    if any(abs(b4.finite_number(eq.get(i),"SOURCE_QERR"))>b4.EQ_LIMIT for i in range(eq.size())):
        raise ValueError("SOURCE_EQUALITY")
    if any(abs(b4.finite_number(coords[name].getValue(state),"SOURCE_COORD")-vals[name])>1e-9 for name in names):
        raise ValueError("SOURCE_REALIZED_COORD")
    s=np.array([muscles.get(i).getLength(state) for i in range(80)])
    source_seconds=time.perf_counter()-start
    start=time.perf_counter()
    mc.set_pose(native,data,direct,driven,vals)
    residual,rows=mc.equality_residual(native,data)
    if rows!=n_eq or abs(b4.finite_number(residual,"NATIVE_EQ"))>b4.EQ_LIMIT:
        raise ValueError("NATIVE_EQUALITY")
    for j,name in direct.items():
        q=b4.finite_number(data.qpos[native.jnt_qposadr[j]],"NATIVE_COORD")
        if abs(q-vals[name])>1e-9:
            raise ValueError("NATIVE_REALIZED_COORD")
    for name in COORDS:
        js=[j for j,n in direct.items() if n==name]
        if len(js)!=1:
            raise ValueError("AMBIGUOUS_TEST_COORD")
        j=js[0]
        if native.jnt_limited[j] and (vals[name]<native.jnt_range[j,0]-1e-10 or vals[name]>native.jnt_range[j,1]+1e-10):
            raise ValueError("NATIVE_RANGE")
    m=np.asarray(data.ten_length[tids],dtype=float).copy()
    native_seconds=time.perf_counter()-start
    if any(x.shape!=(80,) or not np.all(np.isfinite(x)) or np.any(x<0) for x in (s,m)):
        raise ValueError("INVALID_LENGTH")
    return np.array([s,m]),np.array([source_seconds,native_seconds])


def measure(context, poses):
    l=np.zeros((2,N,80))
    a=np.zeros((2,N,80,4))
    a10=np.zeros_like(a)
    elapsed=np.zeros(2)
    for p,base in enumerate(poses):
        l[:,p],cost=observe(context,base)
        elapsed+=cost
        for j,k in enumerate(b4.COORDINATES):
            for h,out in ((b4.FD_H,a),(b4.FD_10H,a10)):
                plus=dict(base);minus=dict(base)
                plus[k]+=h;minus[k]-=h
                v,ct=observe(context,plus)
                z,cz=observe(context,minus)
                elapsed+=ct+cz
                out[:,p,:,j]=-(v-z)/(2*h)
    good=np.mean(np.abs(a-a10)<=TOL,axis=(2,3))
    if not np.all(np.isfinite(a)) or np.any(good<b4.FD_COVERAGE):
        raise ValueError("FRESH_FD_GATE")
    return l,a,a10,dict(source_eval_s=float(elapsed[0]),native_eval_s=float(elapsed[1]),
                        evaluations_per_engine=N*17,minimum_state_fd_agreement=float(good.min()))


def summarize(l,a,groups):
    if l.shape!=(2,N,80) or a.shape!=(2,N,80,4):
        raise ValueError("SHAPE")
    out={}
    for label,idx in groups.items():
        out[label]=dict(length=metric(l[1][:,idx]-l[0][:,idx]),
                        signed_arm=metric(a[1][:,idx,:]-a[0][:,idx,:]),
                        arm_increment_error=metric(np.diff(a[1][:,idx,:],axis=0)-np.diff(a[0][:,idx,:],axis=0)))
    def exceeds(label):
        return any(v["samples_over_5mm"]>0 for v in out[label].values())
    decision=("BROAD_GEOMETRY_DISCREPANCY" if exceeds("other_selected") or exceeds("remaining") else
              "RESIDUAL_TWO_ONLY" if exceeds("unresolved_two") else "NO_SCREEN_EXCEEDANCE")
    return dict(groups=out,screen_class=decision)


def initialize_times(path,xml):
    import opensim
    import mujoco
    from osim2mujoco.checks import mujoco_compare as mc
    t=time.perf_counter()
    model=opensim.Model(str(path))
    state=model.initSystem()
    source=time.perf_counter()-t
    t=time.perf_counter()
    native,_=mc.load_without_meshes(str(xml))
    data=mujoco.MjData(native)
    converted=time.perf_counter()-t
    return dict(source_load_init_s=source,native_load_init_s=converted)


def observer(state,fixed,combined,final,trial,replay):
    global STAGE
    STAGE="frozen_replay_gate"
    replay_gate(replay)
    groups=groups_from_routes(state,fixed,final)
    poses=fresh_poses(state["context"][4])
    previous=list(b11.poses(state["context"]))+list(b12.train_poses(state["context"]))
    for knees,hips in zip(b4.p0.CORE_KNEES,b4.p0.CORE_HIPS):
        p=dict(state["context"][4])
        p.update(zip(("knee_angle_r","knee_angle_l"),knees))
        p.update(zip(("hip_flexion_r","hip_flexion_l"),hips))
        previous.append(p)
    check_novel(poses,previous)
    outputs={}
    arrays={}
    for label,root in (("D4B12",combined),("D4B13",final)):
        STAGE=label+"_fresh_geometry"
        xml=trial.with_name(label+"_fresh_ephemeral.xml")
        try:
            ET.ElementTree(root).write(xml,encoding="utf-8",xml_declaration=True)
            ctx=b4.p1.setup_model(state["path"],xml)
            if b13.b9.runtime_muscle_names(ctx)!=state["names"]:
                raise ValueError("FRESH_MUSCLE_NAMES")
            knees=[(p["knee_angle_r"],p["knee_angle_l"]) for p in poses]
            hips=[(p["hip_flexion_r"],p["hip_flexion_l"]) for p in poses]
            import opensim
            fk=b4.p0.verify_one_cohort(opensim.Model(str(state['path'])),xml,knees,hips,"fresh_21")
            if fk["classification"]!="PASS":
                raise ValueError("FRESH_FK_GATE")
            l,a,a10,timing=measure(ctx,poses)
            repeat=b4.p1.setup_model(state["path"],xml)
            if b13.b9.runtime_muscle_names(repeat)!=state["names"]:
                raise ValueError("REPEAT_MUSCLE_NAMES")
            rl,ra,ra10,_=measure(repeat,poses)
            delta=max(float(np.max(np.abs(l-rl))),float(np.max(np.abs(a-ra))),float(np.max(np.abs(a10-ra10))))
            if delta>TOL:
                raise ValueError("REPEAT_GEOMETRY")
            arrays[label]=(l,a,a10)
            outputs[label]=dict(summary=summarize(l,a,groups),fk=fk,repeat_max_delta_m=delta,
                                timing=dict(**timing,**initialize_times(state["path"],xml)))
        finally:
            xml.unlink(missing_ok=True)
    STAGE="fresh_cross_variant_invariance"
    l0,a0,h0=arrays["D4B12"]
    l1,a1,h1=arrays["D4B13"]
    unchanged=groups["remaining"]+groups["unresolved_two"]
    invariant=max(float(np.max(np.abs(l0[0]-l1[0]))),float(np.max(np.abs(a0[0]-a1[0]))),
                  float(np.max(np.abs(l0[1][:,unchanged]-l1[1][:,unchanged]))),
                  float(np.max(np.abs(a0[1][:,unchanged,:]-a1[1][:,unchanged,:]))))
    if invariant>TOL:
        raise ValueError("CROSS_VARIANT_INVARIANCE")
    return dict(variants=outputs,unchanged_geometry_max_delta_m=invariant,states=N,
                threshold_mm=5,original_50pct_gate_changed=False,converter_corrected=False,
                independent_converter_training_holdout=False,dynamic_or_clinical_go=False)


def main():
    try:
        # New states are only evaluated by the observer AFTER frozen replay and gates.
        def extension(*args):
            return b13.extension(*args,observer=observer)
        r=b12.run(extension=extension)
        if r["status"]!="ROUTING_CANDIDATE_VALID_MEASURED":
            raise ValueError("D4B12_STATUS")
        result=r["result"]["extension"]["fresh_state_comparison"]
        print("D4B15_FRESH_AGGREGATE",json.dumps(result,sort_keys=True,allow_nan=False))
        print("D4B15_FRESH_FINAL VALID_MEASURED no_dynamic_go")
        return 0
    except Exception as exc:
        # Only coarse labels; never raw messages, anatomical arrays, or paths.
        print("D4B15_FRESH_FINAL",json.dumps(dict(status="ERROR",stage=STAGE,baseline_stage=b12.STAGE,
              residual_stage=b13.STAGE,error_type=type(exc).__name__)))
        return 1

if __name__=="__main__":
    sys.exit(main())
