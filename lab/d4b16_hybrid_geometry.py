"""D4B16: in-memory, named geometry adapter. No native dynamics modifications."""
import json
import sys
import time
import xml.etree.ElementTree as ET
import numpy as np
from lab import d4b15_fresh_state_geometry as b15
from lab import d4b4_static_joint_moments as b4
from lab import d4b12_source_range_routing as b12
from lab import d4b13_residual_wrap_routing as b13

TOL=1e-6
LIMIT=.005
STAGE="preflight"

def name_indices(expected, actual):
    expected=tuple(expected); actual=tuple(actual)
    if len(set(expected))!=len(expected) or len(set(actual))!=len(actual) or set(expected)!=set(actual):
        raise ValueError("NAME_MAPPING")
    return np.array([actual.index(x) for x in expected],dtype=int)

def midpoint_poses(defaults):
    return [dict(defaults,**dict(zip(b15.COORDS,(1-t)*np.array(b15.START)+t*np.array(b15.END))))
            for t in (np.arange(20)+.5)/20]

def perturb(p,k,h):
    plus=dict(p);minus=dict(p)
    plus[k]+=h;minus[k]-=h
    return plus,minus

def finite(x,shape):
    x=np.asarray(x,dtype=float)
    if x.shape!=shape or not np.all(np.isfinite(x)):
        raise ValueError("ARRAY_CONTRACT")
    return x

def derivatives(lengths,p,h):
    return np.stack([-(lengths(u)-lengths(v))/(2*h)
                     for k in b4.COORDINATES for u,v in [perturb(p,k,h)]],axis=-1)

class Adapter:
    def __init__(self, observe_pair, canonical, source_names, native_names, selected,
                 length_unit="m", angle_unit="rad", sign="negative_dL_dq"):
        if (length_unit,angle_unit,sign)!=("m","rad","negative_dL_dq"):
            raise ValueError("UNIT_SIGN_CONTRACT")
        self.canonical=tuple(canonical)
        self.n=len(self.canonical)
        self.sidx=name_indices(canonical,source_names)
        self.midx=name_indices(canonical,native_names)
        if len(selected)!=2 or len(set(selected))!=2 or not set(selected)<=set(canonical):
            raise ValueError("TARGET_MAPPING")
        self.mask=np.array([n in selected for n in canonical])
        self.observe_pair=observe_pair

    def aligned(self,p):
        s,m=finite(self.observe_pair(p),(2,self.n))
        if np.any(s<0) or np.any(m<0):
            raise ValueError("NEGATIVE_LENGTH")
        return np.stack((s[self.sidx],m[self.midx]))

    def choose(self,pair):
        # Same route selector for lengths and every signed derivative.
        mask=self.mask.reshape((self.n,)+(1,)*(pair.ndim-2))
        return np.where(mask,pair[0],pair[1])

    def length(self,p):
        return self.choose(self.aligned(p))

    def evaluate(self,p):
        l=self.aligned(p)
        a=derivatives(self.aligned,p,b4.FD_H)
        return self.choose(l),self.choose(a)

def native_adapter(context,canonical,selected):
    import mujoco
    muscles=context[5];native=context[6];tids=context[11]
    source_names=[muscles.get(i).getName() for i in range(muscles.getSize())]
    native_names=[]
    for tid in tids:
        name=mujoco.mj_id2name(native,mujoco.mjtObj.mjOBJ_TENDON,int(tid))
        if not name or not name.endswith("_tendon"):
            raise ValueError("NATIVE_NAME_MAPPING")
        native_names.append(name[:-7])
    # Reference evaluator is independently indexed by canonical order.
    if tuple(source_names)!=tuple(canonical) or tuple(native_names)!=tuple(canonical):
        raise ValueError("NATIVE_REFERENCE_ORDER")
    return Adapter(lambda p:b15.observe(context,p)[0],canonical,source_names,native_names,selected)

def check_derivatives(reported,fd,fd10,idx):
    a=finite(reported,(80,4));f=finite(fd,(80,4));g=finite(fd10,(80,4))
    delta=float(np.max(np.abs(a-f)))
    consistent=np.abs(f-g)<=TOL
    coverage=float(np.mean(consistent))
    if delta>TOL or coverage<.99 or not np.all(consistent[idx,:]):
        raise ValueError("ADAPTER_FD_GATE")
    return delta,coverage

def check_mapping(l,a,s,m,sa,ma,idx,rest):
    errors=[np.max(np.abs(l[idx]-s[idx])),np.max(np.abs(a[idx]-sa[idx,:])),
            np.max(np.abs(l[rest]-m[rest])),np.max(np.abs(a[rest]-ma[rest,:]))]
    if not np.all(np.isfinite(errors)) or max(errors)>TOL:
        raise ValueError("ADAPTER_ROUTE_REGRESSION")
    return float(max(errors[:2])),float(max(errors[2:]))

def reference(ctx,poses):
    lengths=[];arms=[];coverage=1.
    for p in poses:
        def fn(q):return b15.observe(ctx,q)[0]
        l=finite(fn(p),(2,80))
        a=finite(derivatives(fn,p,b4.FD_H),(2,80,4))
        a10=finite(derivatives(fn,p,b4.FD_10H),(2,80,4))
        c=float(np.mean(np.abs(a-a10)<=TOL,axis=(1,2)).min())
        if c<.99:
            raise ValueError("REFERENCE_FD_GATE")
        coverage=min(coverage,c)
        lengths.append(l);arms.append(a)
    return np.stack(lengths,axis=1),np.stack(arms,axis=1),coverage

def sample(adapter,poses,verify=True):
    lengths=[];arms=[];timing=0.;fd_delta=0.;coverage=1.
    idx=np.flatnonzero(adapter.mask)
    for p in poses:
        t=time.perf_counter()
        l,a=adapter.evaluate(p)
        timing+=time.perf_counter()-t
        if verify:
            # Different composition order: differentiate the adapter's *output length*
            # rather than selecting per-engine derivatives. Both step sizes independent.
            fd=derivatives(adapter.length,p,b4.FD_H)
            fd10=derivatives(adapter.length,p,b4.FD_10H)
            d,c=check_derivatives(a,fd,fd10,idx)
            fd_delta=max(fd_delta,d);coverage=min(coverage,c)
        lengths.append(l);arms.append(a)
    return np.stack(lengths),np.stack(arms),dict(adapter_eval_s=timing,
                adapter_calls=len(poses),fd_max_delta_m=fd_delta,fd_min_agreement=coverage)

def summarize(l,a,groups):
    out={}
    for label,idx in groups.items():
        out[label]=dict(length=b15.metric(l[:,idx]),
                         signed_arm=b15.metric(a[:,idx,:]),
                         arm_increment_error=b15.metric(np.diff(a[:,idx,:],axis=0)))
    return out

def screen_pass(groups):
    return all(v["samples_over_5mm"]==0 for group in groups.values() for v in group.values())

def replay_d4b15(metrics):
    # Independently recorded prior aggregate maxima, rounded to 0.001 mm.
    targets={"unresolved_two":(8.280,10.912,.527),
             "other_selected":(.363,4.784,.482),
             "remaining":(1.904,4.187,.519)}
    for group,expected in targets.items():
        for key,v in zip(("length","signed_arm","arm_increment_error"),expected):
            if abs(metrics[group][key]["max_abs_mm"]-v)>.002:
                raise ValueError("D4B15_NUMERIC_REGRESSION")
    if metrics["unresolved_two"]["length"]["samples_over_5mm"]!=42 or metrics["unresolved_two"]["signed_arm"]["samples_over_5mm"]!=31:
        raise ValueError("D4B15_COUNT_REGRESSION")
    if not screen_pass({k:v for k,v in metrics.items() if k!="unresolved_two"}):
        raise ValueError("D4B15_OUTSIDE_GROUP_REGRESSION")

def observer(state,fixed,combined,final,trial,replay):
    global STAGE
    STAGE="frozen_replay"
    b15.replay_gate(replay)
    groups=b15.groups_from_routes(state,fixed,final)
    idx=groups["unresolved_two"];rest=groups["other_selected"]+groups["remaining"]
    canonical=state["names"];selected=[canonical[i] for i in idx]
    defaults=state["context"][4]
    prior=b15.fresh_poses(defaults);middle=midpoint_poses(defaults)
    previous=list(b15.b11.poses(state["context"]))+list(b12.train_poses(state["context"]))
    for knees,hips in zip(b4.p0.CORE_KNEES,b4.p0.CORE_HIPS):
        p=dict(defaults)
        p.update(zip(("knee_angle_r","knee_angle_l"),knees))
        p.update(zip(("hip_flexion_r","hip_flexion_l"),hips))
        previous.append(p)
    b15.check_novel(prior,previous)
    vec=lambda p:np.array([p[k] for k in b15.COORDS])
    if len(middle)!=20 or len(set(tuple(vec(p)) for p in middle))!=20 or any(
        np.max(np.abs(vec(p)-vec(q)))<=1e-10 for p in middle for q in prior+previous):
        raise ValueError("MIDPOINT_OVERLAP")
    xml=trial.with_name("d4b16_ephemeral.xml")
    outputs={}
    try:
        ET.ElementTree(final).write(xml,encoding="utf-8",xml_declaration=True)
        for label,poses in (("regression_21",prior),("midpoints_20",middle)):
            STAGE=label+"_fk"
            import opensim
            knees=[(p["knee_angle_r"],p["knee_angle_l"]) for p in poses]
            hips=[(p["hip_flexion_r"],p["hip_flexion_l"]) for p in poses]
            fk=b4.p0.verify_one_cohort(opensim.Model(str(state["path"])),xml,knees,hips,label)
            if fk["classification"]!="PASS":
                raise ValueError("FK_GATE")
            STAGE=label+"_reference"
            ref=b4.p1.setup_model(state["path"],xml)
            if b13.b9.runtime_muscle_names(ref)!=canonical:
                raise ValueError("REFERENCE_NAMES")
            rl,ra,rc=reference(ref,poses)
            native=summarize(rl[1]-rl[0],ra[1]-ra[0],groups)
            if label=="regression_21":
                replay_d4b15(native)
            STAGE=label+"_adapter"
            t=time.perf_counter()
            ctx=b4.p1.setup_model(state["path"],xml)
            adapter=native_adapter(ctx,canonical,selected)
            init=time.perf_counter()-t
            l,a,timing=sample(adapter,poses)
            deltas=[check_mapping(l[p],a[p],rl[0,p],rl[1,p],ra[0,p],ra[1,p],idx,rest)
                    for p in range(len(poses))]
            STAGE=label+"_repeat"
            repeat=native_adapter(b4.p1.setup_model(state["path"],xml),canonical,selected)
            ll,aa,_=sample(repeat,poses)
            repeat_delta=max(float(np.max(np.abs(l-ll))),float(np.max(np.abs(a-aa))))
            if repeat_delta>TOL:
                raise ValueError("ADAPTER_REPEAT")
            hybrid=summarize(l-rl[0],a-ra[0],groups)
            outputs[label]=dict(states=len(poses),native=native,hybrid=hybrid,screen_pass=screen_pass(hybrid),
                reference_fd_min_agreement=rc,substituted_max_delta_m=max(x[0] for x in deltas),
                untouched_max_delta_m=max(x[1] for x in deltas),repeat_max_delta_m=repeat_delta,
                timing=dict(adapter_init_s=init,**timing),fk=fk)
    finally:
        xml.unlink(missing_ok=True)
    return dict(cohorts=outputs,adapter_screen_pass=all(v["screen_pass"] for v in outputs.values()),
        threshold_mm=5,original_50pct_gate_changed=False,converter_corrected=False,
        independent_converter_training_holdout=False,dynamic_or_clinical_go=False,
        runtime_uses_full_source_and_native_length_evaluations=True)

def main():
    try:
        def extension(*args):
            return b13.extension(*args,observer=observer)
        r=b12.run(extension=extension)
        if r["status"]!="ROUTING_CANDIDATE_VALID_MEASURED":
            raise ValueError("D4B12_STATUS")
        result=r["result"]["extension"]["fresh_state_comparison"]
        print("D4B16_HYBRID_AGGREGATE",json.dumps(result,sort_keys=True,allow_nan=False))
        print("D4B16_HYBRID_FINAL", "KINEMATIC_INTERFACE_SCREEN_PASS" if result["adapter_screen_pass"] else "KINEMATIC_INTERFACE_SCREEN_FAIL","no_dynamic_go")
        return 0
    except Exception as exc:
        # Only whitelisted stages and exception class, never model names or raw traces.
        print("D4B16_HYBRID_FINAL",json.dumps(dict(status="ERROR",stage=STAGE,baseline_stage=b12.STAGE,
              residual_stage=b13.STAGE,error_type=type(exc).__name__)))
        return 1

if __name__=="__main__":
    sys.exit(main())
