"""D4B3: original public Rajagopal2023 versus fitted stage3 MuJoCo static muscle force.

Only aggregated output; no private data; original and derivative source transient.
All thresholds preregistered in lab/D4B3_STATIC_MUSCLE_FORCE_PROTOCOL_2026-11-28.md.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from lab import d4b1_open_model_native as p0
from lab import d4b2_muscle_path_screen as p1

MODEL_NAME = "RajagopalLaiUhlrich2023"
ACTIVATIONS = (0., .25, .5, 1.)
EXPECTED_MUSCLES = 80
FINITE_FRACTION_MIN = .99
EQ_LIMIT = 1e-9
FIBER_FORCE_EQ_FMAX_FRACTION = 1e-6
STAGE = "preflight"
STATUS = "FORCE_SCREEN_VALID_MEASURED"


def stage(name):
    global STAGE
    accepted = {"source_identity", "source_topology", "stage3_conversion",
                "stage3_native_compile", "muscle_name_mapping",
                "core_force", "extension_force", "completed"}
    if name not in accepted:
        raise ValueError("UNKNOWN_STAGE")
    STAGE = name


def finite_number(x, label):
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise ValueError("NONNUMERIC_" + label) from None
    if not math.isfinite(v):
        raise ValueError("NONFINITE_" + label)
    return v


def summarize_forces(source_force, native_force, fmax, usable, source_fiber,
                     clamped, source_failures, cohort):
    """Pure source-free validity + force error aggregation; no force accuracy PASS."""
    a=np.asarray(source_force, dtype=float)
    b=np.asarray(native_force, dtype=float)
    f=np.asarray(fmax, dtype=float)
    mask=np.asarray(usable, dtype=bool)
    fib=np.asarray(source_fiber, dtype=float)
    clamp=np.asarray(clamped, dtype=bool)
    if a.ndim != 3 or a.shape[0] != 4 or a.shape[1] not in (2,4) or a.shape[2] != 80:
        raise ValueError("INVALID_SOURCE_FORCE_COVERAGE")
    if any(v.shape != a.shape for v in (b,mask,fib,clamp)) or f.shape != (80,):
        raise ValueError("INVALID_MUSCLE_FORCE_ARRAY_SHAPES")
    if not np.all(np.isfinite(f)) or np.any(f <= 0):
        raise ValueError("INVALID_SOURCE_FMAX")
    if not np.all(np.isfinite(b)):
        raise ValueError("NONFINITE_NATIVE_FORCES")
    if int(source_failures)<0:
        raise ValueError("NEGATIVE_EQUILIBRIUM_FAILURES")
    if np.any(mask & (~np.isfinite(a) | ~np.isfinite(fib))):
        raise ValueError("NONFINITE_MARKED_USABLE_REFERENCE")
    if np.any(mask & (np.abs(a-fib)>FIBER_FORCE_EQ_FMAX_FRACTION*f[None,None,:])):
        raise ValueError("SOURCE_FIBER_TENDON_NOT_IN_EQUILIBRIUM")
    if np.any(mask & clamp & (np.abs(a-fib)>FIBER_FORCE_EQ_FMAX_FRACTION*f[None,None,:])):
        raise ValueError("INVALID_CLAMP_CLASSIFICATION")
    coverage=mask.mean(axis=1)
    min_cov=float(np.min(coverage))
    complete=bool(np.all(coverage >= FINITE_FRACTION_MIN))
    summary={}
    for k,activation in enumerate(ACTIVATIONS):
        valid=mask[k]
        error_pct=np.abs((b[k]-a[k])/f[None,:]*100.)
        selected=error_pct[valid]
        muscle_rms=[]
        for j in range(80):
            vals=error_pct[:,j][valid[:,j]]
            if vals.size:
                muscle_rms.append(float(np.sqrt(np.mean(vals**2))))
        summary[f"a{activation:g}"]={
            "compared_samples":int(selected.size),
            "expected_samples":int(a.shape[1]*80),
            "usable_muscles":int(np.count_nonzero(coverage[k] >= FINITE_FRACTION_MIN)),
            "rms_pct_fmax":round(float(np.sqrt(np.mean(selected**2))),7) if selected.size else None,
            "mean_absolute_pct_fmax":round(float(np.mean(selected)),7) if selected.size else None,
            "median_absolute_pct_fmax":round(float(np.median(selected)),7) if selected.size else None,
            "p95_absolute_pct_fmax":round(float(np.percentile(selected,95)),7) if selected.size else None,
            "max_absolute_pct_fmax":round(float(np.max(selected)),7) if selected.size else None,
            "worst_muscle_rms_pct_fmax":round(float(max(muscle_rms)),7) if muscle_rms else None,
        }
    valid_finite=int(np.count_nonzero(np.isfinite(a) & np.isfinite(fib)))
    return {
        "cohort":cohort,"poses":int(a.shape[1]),"muscles":80,
        "activations":list(ACTIVATIONS),
        "expected_original_force_samples":int(a.size),
        "usable_source_native_force_samples":int(np.count_nonzero(mask)),
        "original_finite_tendon_and_fiber_samples":valid_finite,
        "original_equilibrium_failures_pose_activation":int(source_failures),
        "clamped_source_samples":int(np.count_nonzero(clamp)),
        "minimum_per_muscle_activation_usable_fraction":round(min_cov,6),
        "coverage_99pct_gate":complete,
        "errors_pct_original_individual_fmax":summary,
        "classification":STATUS if complete else "SOURCE_EQUILIBRIUM_COVERAGE_FAIL",
        "absolute_muscle_force_accuracy_pass":"NOT_ESTABLISHED",
    }


def force_cohort(context, knees, hips, label):
    import opensim
    import mujoco
    from osim2mujoco.checks import mujoco_compare as mc
    from osim2mujoco.checks import mujoco_forces as mf

    (model, state, coords, coord_names, defaults, muscles, native, data,
     direct, driven, couplers, tids, n_eq) = context
    if len(knees) not in (2,4) or len(knees) != len(hips):
        raise ValueError("INCONSISTENT_FROZEN_POSES")
    aids=[]
    fmax=[]
    min_fiber=[]
    for i in range(EXPECTED_MUSCLES):
        mu=muscles.get(i)
        aid=mujoco.mj_name2id(native,mujoco.mjtObj.mjOBJ_ACTUATOR,mu.getName())
        if aid<0 or int(native.actuator_dyntype[aid]) != int(mujoco.mjtDyn.mjDYN_MUSCLE):
            raise ValueError("MISSING_NATIVE_MUSCLE_ACTUATOR")
        address=int(mf.act_index(native,aid))
        if address < 0 or address >= native.na:
            raise ValueError("INVALID_NATIVE_MUSCLE_ACTIVATION_INDEX")
        aids.append((aid,address))
        fm=finite_number(mu.getMaxIsometricForce(),"FMAX")
        if fm<=0:
            raise ValueError("NONPOSITIVE_ORIGINAL_FMAX")
        fmax.append(fm)
        cl=getattr(opensim,mu.getConcreteClassName()).safeDownCast(mu)
        min_fiber.append(finite_number(cl.getMinimumFiberLength(),"MIN_FIBER"))
    if len({a for a,_ in aids})!=EXPECTED_MUSCLES or len({adr for _,adr in aids})!=EXPECTED_MUSCLES:
        raise ValueError("DUPLICATE_MUSCLE_ACTUATOR_OR_STATE_INDEX")

    count=len(knees)
    src_force=np.full((4,count,80),np.nan)
    src_fiber=np.full_like(src_force,np.nan)
    native_force=np.full_like(src_force,np.nan)
    held=np.full_like(src_force,np.nan)
    clamped=np.zeros_like(src_force,dtype=bool)
    usable=np.zeros_like(src_force,dtype=bool)
    failures=0
    worst_qerr=worst_eq=0.
    for p,(knee,hip) in enumerate(zip(knees,hips)):
        values=dict(defaults)
        values.update(zip(("knee_angle_r","knee_angle_l"),knee))
        values.update(zip(("hip_flexion_r","hip_flexion_l"),hip))
        for dep,inds,cc in couplers:
            v=opensim.Vector(len(inds),0.)
            for j,name in enumerate(inds):
                v.set(j,values[name])
            values[dep]=finite_number(cc.getFunction().calcValue(v),"COUPLER")
        for name in coord_names:
            c=coords[name]
            if c.getLocked(state):
                if abs(c.getValue(state)-values[name])>1e-10:
                    raise ValueError("LOCKED_COORDINATE_MISMATCH")
            else:
                c.setValue(state,values[name],False)
        model.realizePosition(state)
        qerr=state.getQErr()
        for i in range(qerr.size()):
            worst_qerr=max(worst_qerr,abs(finite_number(qerr.get(i),"SOURCE_QERR")))
        if worst_qerr>EQ_LIMIT:
            raise ValueError("SOURCE_POSITION_QERR")
        data.qpos[:]=mc.solve_qpos(native,direct,driven,values)
        data.qvel[:]=0
        for k,requested in enumerate(ACTIVATIONS):
            for i in range(80):
                muscles.get(i).setActivation(state,requested)
            equilibrium=True
            try:
                model.equilibrateMuscles(state)
                model.realizeDynamics(state)
            except Exception:
                equilibrium=False
                failures+=1
            if equilibrium:
                for i in range(80):
                    mu=muscles.get(i)
                    actual=finite_number(mu.getActivation(state),"HELD_ACTIVATION")
                    if not (0 <= actual <= 1):
                        raise ValueError("INVALID_SOURCE_HELD_ACTIVATION")
                    held[k,p,i]=actual
                    src_force[k,p,i]=finite_number(mu.getTendonForce(state),"SOURCE_TENDON_FORCE")
                    src_fiber[k,p,i]=finite_number(mu.getFiberForceAlongTendon(state),"SOURCE_FIBER_FORCE")
                    clamped[k,p,i]=(finite_number(mu.getFiberLength(state),"FIBER_LENGTH")<=min_fiber[i])
                    residual=abs(src_force[k,p,i]-src_fiber[k,p,i])
                    usable[k,p,i]=residual<=FIBER_FORCE_EQ_FMAX_FRACTION*fmax[i]
            for i,(_,address) in enumerate(aids):
                data.act[address]=held[k,p,i] if np.isfinite(held[k,p,i]) else requested
            mujoco.mj_forward(native,data)
            residual,rows=mc.equality_residual(native,data)
            worst_eq=max(worst_eq,p1.finite_nonnegative(residual,"NATIVE_EQ"))
            if rows!=n_eq or worst_eq>EQ_LIMIT:
                raise ValueError("INVALID_NATIVE_JOINT_EQUALITIES")
            native_force[k,p]=[-finite_number(data.actuator_force[aid],"NATIVE_FORCE")
                               for aid,_ in aids]
    if not np.all(np.isfinite(native_force)):
        raise ValueError("NATIVE_FORCE_NONFINITE")
    outcome=summarize_forces(src_force,native_force,np.array(fmax),usable,src_fiber,
                              clamped,failures,label)
    outcome["max_source_qerr"]=worst_qerr
    outcome["max_native_equality_residual"]=worst_eq
    outcome["source_fiber_tendon_nonnequilibrium_samples"]=int(np.count_nonzero(
        np.isfinite(src_force)&np.isfinite(src_fiber)&~usable))
    return outcome


def run():
    import opensim
    import mujoco
    if "4.6" not in str(opensim.GetVersion()) or mujoco.__version__!="3.15.0":
        raise ValueError("NATIVE_ENGINE_VERSIONS_MISMATCH")
    root_str=os.environ.get(p0.SOURCE_ROOT_ENV)
    if not root_str:
        raise ValueError("ORIGINAL_PUBLIC_MODEL_ROOT_UNSET")
    root=Path(root_str)
    entry=next((x for x in p0.MODELS if x[0]==MODEL_NAME),None)
    if not entry:
        raise ValueError("ORIGINAL_SOURCE_IDENTITY_MISSING")
    name,blob,size=entry
    path=root/"Models"/"Rajagopal"/(name+".osim")
    stage("source_identity")
    if path.stat().st_size!=size or p0.model_git_sha1(path)!=blob:
        raise ValueError("PINNED_SOURCE_BLOB_MISMATCH")
    stage("source_topology")
    model=opensim.Model(str(path))
    model.initSystem()
    if (model.getMuscles().getSize(),model.getBodySet().getSize(),
            model.getJointSet().getSize(),model.getCoordinateSet().getSize())!=(80,22,22,39):
        raise ValueError("SOURCE_ORIGINAL_TOPOLOGY_MISMATCH")
    with tempfile.TemporaryDirectory(prefix="parkour_public_force_screen_") as dirname:
        folder=Path(dirname)
        output=folder/"stage123"
        stage("stage3_conversion")
        code=p0.converter_command(["convert",str(path),str(output),
                                     "--geometry",str(path.parent/"Geometry"),
                                     "--steps","1","2","3"],timeout=7200)
        if code!=0:
            raise ValueError("PINNED_STAGE3_CONVERSION_UNSUCCESSFUL")
        native_xml=output/(name+"_cvt3.xml")
        if not native_xml.is_file():
            raise ValueError("STAGE3_CONVERTED_XML_MISSING")
        stage("stage3_native_compile")
        context=p1.setup_model(path,native_xml)
        stage("muscle_name_mapping")
        stage("core_force")
        core=force_cohort(context,p0.CORE_KNEES,p0.CORE_HIPS,"core")
        stage("extension_force")
        extension=force_cohort(context,p0.EXTRA_KNEES,p0.EXTRA_HIPS,"2023_only")
        stage("completed")
        results={"experiment":"D4B3","model":MODEL_NAME,"stage3_fitted":True,
                 "core":core,"beyond_120deg":extension,
                 "source_pinned_commit":p0.SOURCE_COMMIT,
                 "converter_pinned_commit":p0.CONVERTER_COMMIT,
                 "classification":STATUS if (
                     core["classification"]==STATUS and extension["classification"]==STATUS
                 ) else "FORCE_SCREEN_INVALID",
                 "dynamic_STS_validated":False,"muscle_force_accuracy_pass":False,
                 "private_data_used":False}
        return results


def main():
    try:
        result=run()
    except Exception as exc:
        print("D4B3_FORCE_FINAL",json.dumps({
            "classification":"ERROR","failure_stage":STAGE,
            "error_type":type(exc).__name__}))
        return 1
    print("D4B3_FORCE_AGGREGATE",json.dumps(result,sort_keys=True))
    print("D4B3_FORCE_FINAL",result["classification"],
          "clinical_or_dynamic_STS_validated=false")
    return 0 if result["classification"]==STATUS else 1


if __name__=="__main__":
    sys.exit(main())
