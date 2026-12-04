"""D4B4: public-original-source 2023 muscle-derived knee/hip joint moments.

Fitted stage3 native MuJoCo vs original OpenSim, at preregistered 4+2 poses.
The full native source and converted source stay ephemeral in public Actions.
Only aggregate moment-error statistics and coarse statuses are printed.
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
from lab import d4b3_static_muscle_force as p3

MODEL = "RajagopalLaiUhlrich2023"
ACTIVATIONS = (0., .25, .5, 1.)
COORDINATES = p1.COORDS
MUSCLES = 80
BODY_MASS_KG = 75.337
FD_H = 1e-6
FD_10H = 1e-5
FD_TOL_M = 1e-6
FD_COVERAGE = .99
EQ_LIMIT = 1e-9
SIGN_FLIP_SOURCE_THRESHOLD_NM = 5.
STATUS = "TORQUE_SCREEN_VALID_MEASURED"
STAGE = "preflight"


def stage(name):
    global STAGE
    allowed = {
        "source_identity", "source_topology", "stage3_conversion",
        "stage3_native_compilation", "joint_muscle_mapping",
        "core_moment_measure", "extension_moment_measure", "aggregation",
    }
    if name not in allowed:
        raise ValueError("INVALID_DIAGNOSTIC_STAGE")
    STAGE = name


def finite_number(x, label):
    try:
        n = float(x)
    except (ValueError, TypeError):
        raise ValueError("NONNUMERIC_" + label) from None
    if not math.isfinite(n):
        raise ValueError("NONFINITE_" + label)
    return n


def summarize_torque(source_forces, native_forces,
                     source_arms, native_arms,
                     source_arms_10h, native_arms_10h,
                     cohort):
    """Pure numeric analysis; never labels torque accuracy as a medical PASS.

    force arrays (activation, pose, muscle); arm arrays (pose, muscle, coord).
    A positive muscle force times -dL/dq yields its signed joint moment [Nm].
    """
    sf = np.asarray(source_forces, dtype=float)
    nf = np.asarray(native_forces, dtype=float)
    os_arms = np.asarray(source_arms, dtype=float)
    mj_arms = np.asarray(native_arms, dtype=float)
    os10 = np.asarray(source_arms_10h, dtype=float)
    mj10 = np.asarray(native_arms_10h, dtype=float)
    if (sf.ndim != 3 or sf.shape[0] != 4
            or sf.shape[1] not in (2,4) or sf.shape[2] != MUSCLES
            or nf.shape != sf.shape):
        raise ValueError("INCOMPLETE_FORCE_MUSCLE_COVERAGE")
    arm_shape = (sf.shape[1], MUSCLES, len(COORDINATES))
    if any(x.shape != arm_shape for x in (os_arms, mj_arms, os10, mj10)):
        raise ValueError("INCOMPLETE_4_JOINT_MOMENT_ARM_COVERAGE")
    if any(not np.all(np.isfinite(v)) for v in (sf,nf,os_arms,mj_arms,os10,mj10)):
        raise ValueError("NONFINITE_FORCE_OR_MOMENT_ARM")
    if np.min(sf) < 0 or np.min(nf) < 0:
        raise ValueError("NEGATIVE_TENDON_FORCE")
    source_fd_fraction = float(np.mean(np.abs(os_arms-os10) <= FD_TOL_M))
    native_fd_fraction = float(np.mean(np.abs(mj_arms-mj10) <= FD_TOL_M))
    good_fd = source_fd_fraction >= FD_COVERAGE and native_fd_fraction >= FD_COVERAGE

    original = np.einsum("apm,pmj->apj",sf,os_arms)
    converted = np.einsum("apm,pmj->apj",nf,mj_arms)
    signed_error = converted - original
    contribution_abs_error = np.sum(
        np.abs(nf[:,:,:,None]*mj_arms[None,:,:,:] -
               sf[:,:,:,None]*os_arms[None,:,:,:]),axis=2)
    if not (np.all(np.isfinite(original)) and
            np.all(np.isfinite(converted)) and
            np.all(np.isfinite(contribution_abs_error))):
        raise ValueError("NONFINITE_NET_TORQUE_OR_CONTRIBUTION_ERROR")
    metrics = {}
    for ai, activation in enumerate(ACTIVATIONS):
        joints = {}
        for j, coord in enumerate(COORDINATES):
            os_net = original[ai,:,j]
            mj_net = converted[ai,:,j]
            e = signed_error[ai,:,j]
            contrib = contribution_abs_error[ai,:,j]
            mask = np.abs(os_net) >= SIGN_FLIP_SOURCE_THRESHOLD_NM
            flip = np.count_nonzero(mask & (np.sign(os_net) != np.sign(mj_net)))
            joints[coord] = {
                "states":int(os_net.size),
                "source_net_moment_rms_Nm":round(float(np.sqrt(np.mean(os_net**2))),7),
                "converted_net_moment_rms_Nm":round(float(np.sqrt(np.mean(mj_net**2))),7),
                "signed_net_error_mean_Nm":round(float(np.mean(e)),7),
                "net_error_rms_Nm":round(float(np.sqrt(np.mean(e**2))),7),
                "net_error_max_abs_Nm":round(float(np.max(np.abs(e))),7),
                "net_error_rms_Nm_per_kg":round(float(np.sqrt(np.mean(e**2))/BODY_MASS_KG),8),
                "absolute_contribution_error_mean_Nm":round(float(np.mean(contrib)),7),
                "absolute_contribution_error_max_Nm":round(float(np.max(contrib)),7),
                "source_moment_sign_flips_above_5Nm":int(flip),
            }
        metrics[f"a{activation:g}"] = joints
    return {
        "cohort":cohort,
        "poses":int(sf.shape[1]),
        "source_muscles":MUSCLES,
        "activations":list(ACTIVATIONS),
        "coordinates":list(COORDINATES),
        "source_native_joint_moment_cells":int(original.size),
        "total_muscle_joint_moment_contributions_per_engine":
            int(sf.shape[0]*sf.shape[1]*MUSCLES*len(COORDINATES)),
        "original_fd_h_vs_10h_consistency_fraction":round(source_fd_fraction,8),
        "native_fd_h_vs_10h_consistency_fraction":round(native_fd_fraction,8),
        "status":STATUS if good_fd else "TORQUE_SCREEN_INVALID_FD",
        "absolute_joint_torque_accuracy_pass":"NOT_ESTABLISHED",
        "joint_moments":metrics,
        "all_muscles_identically_activated":"SYNTHETIC_PROBE_NOT_PHYSIOLOGICAL_STS",
    }


def setup_full_model(path, converted_xml):
    import opensim
    import mujoco
    from osim2mujoco.checks import mujoco_forces as mf

    context = p1.setup_model(path,converted_xml)
    (model, state, coords, coord_names, defaults, muscles,
     native, data, direct, driven, couplers, tids, n_active_eq)=context
    aids=[]
    fmax=[]
    for i in range(MUSCLES):
        mu=muscles.get(i)
        aid=mujoco.mj_name2id(native,mujoco.mjtObj.mjOBJ_ACTUATOR,mu.getName())
        if aid<0 or int(native.actuator_dyntype[aid]) != int(mujoco.mjtDyn.mjDYN_MUSCLE):
            raise ValueError("MISSING_STAGE3_MUSCLE")
        actadr=int(mf.act_index(native,aid))
        if actadr<0 or actadr>=native.na:
            raise ValueError("MISSING_STAGE3_MUSCLE_ACTIVATION_STATE")
        if int(native.actuator_trnid[aid,0]) != int(tids[i]):
            raise ValueError("WRONG_STAGE3_MUSCLE_TENDON_LINK")
        fm=finite_number(mu.getMaxIsometricForce(),"FMAX")
        if fm<=0:
            raise ValueError("INVALID_MUSCLE_FMAX")
        fmax.append(fm)
        aids.append((aid,actadr))
    if len(set(adr for _,adr in aids))!=MUSCLES or len(set(a for a,_ in aids))!=MUSCLES:
        raise ValueError("DUPLICATE_MUSCLE_OR_ACTIVATION_INDEX")
    return context,aids,np.array(fmax)


def measure_cohort(context,aids,fmax,knees,hips,cohort,summarizer=None):
    import opensim
    import mujoco
    from osim2mujoco.checks import mujoco_compare as mc

    (original,state,coords,coord_names,defaults,muscles,
     native,data,direct,driven,couplers,tids,n_active_eq)=context
    P=len(knees)
    if P not in (2,4) or len(hips)!=P:
        raise ValueError("UNFROZEN_NUMBER_OF_POSES")
    src_f=np.zeros((4,P,MUSCLES));mj_f=np.zeros_like(src_f)
    src_ma=np.zeros((P,MUSCLES,4));mj_ma=np.zeros_like(src_ma)
    src_10=np.zeros_like(src_ma);mj_10=np.zeros_like(src_ma)
    qerr_max=res_max=0.
    equilibrium_failures=0
    clamped_but_equilibrated=0
    perturb_and_nominal_checks=0

    def assign_source_and_native(values):
        nonlocal qerr_max,res_max,perturb_and_nominal_checks
        vals=dict(values)
        for dependent,ind,cc in couplers:
            v=opensim.Vector(len(ind),0.)
            for k,name in enumerate(ind):
                v.set(k,vals[name])
            vals[dependent]=finite_number(cc.getFunction().calcValue(v),"SOURCE_COUPLING")
        for name in coord_names:
            c=coords[name]
            if c.getLocked(state):
                if abs(finite_number(c.getValue(state),"LOCKED_SOURCE_COORD")-vals[name])>1e-10:
                    raise ValueError("LOCKED_SOURCE_COORDINATE_MISMATCH")
            else:
                c.setValue(state,vals[name],False)
        original.realizePosition(state)
        eq=state.getQErr()
        for k in range(eq.size()):
            qerr_max=max(qerr_max,abs(finite_number(eq.get(k),"SOURCE_QERR")))
        if qerr_max>EQ_LIMIT:
            raise ValueError("SOURCE_QERR_OVER_LIMIT")
        source_lengths=np.array([finite_number(muscles.get(i).getLength(state),"SOURCE_LENGTH")
                                 for i in range(MUSCLES)])
        mc.set_pose(native,data,direct,driven,vals)
        native_eq,rows=mc.equality_residual(native,data)
        res_max=max(res_max,finite_number(native_eq,"NATIVE_EQ"))
        if rows!=n_active_eq or res_max>EQ_LIMIT:
            raise ValueError("MISSING_NATIVE_EQUALITY_ROWS")
        native_lengths=np.array(data.ten_length[tids],dtype=float)
        if (np.any(source_lengths<0) or not np.all(np.isfinite(native_lengths)) or
                np.any(native_lengths<0)):
            raise ValueError("NONFINITE_OR_NEGATIVE_MUSCLE_LENGTH")
        perturb_and_nominal_checks+=1
        return source_lengths,native_lengths

    for p,(knee,hip) in enumerate(zip(knees,hips)):
        base=dict(defaults)
        base.update(zip(("knee_angle_r","knee_angle_l"),knee))
        base.update(zip(("hip_flexion_r","hip_flexion_l"),hip))
        assign_source_and_native(base)
        for j,coord in enumerate(COORDINATES):
            for h,store_s,store_m in (
                    (FD_H,src_ma,mj_ma),(FD_10H,src_10,mj_10)):
                plus=dict(base);plus[coord]+=h
                minus=dict(base);minus[coord]-=h
                sl_plus,ml_plus=assign_source_and_native(plus)
                sl_minus,ml_minus=assign_source_and_native(minus)
                store_s[p,:,j]=-(sl_plus-sl_minus)/(2*h)
                store_m[p,:,j]=-(ml_plus-ml_minus)/(2*h)
        # Re-establish the nominal pose *after* all FD perturbations,
        # before any original source equilibrium calculation.
        assign_source_and_native(base)
        data.qvel[:]=0.
        for ai, activation in enumerate(ACTIVATIONS):
            for mi in range(MUSCLES):
                muscles.get(mi).setActivation(state,activation)
            try:
                original.equilibrateMuscles(state)
                original.realizeDynamics(state)
            except Exception:
                equilibrium_failures+=1
                raise ValueError("ORIGINAL_STATIC_MUSCLE_EQUILIBRIUM_FAILED") from None
            for mi in range(MUSCLES):
                mu=muscles.get(mi)
                tendon=finite_number(mu.getTendonForce(state),"ORIGINAL_TENDON_FORCE")
                fiber=finite_number(mu.getFiberForceAlongTendon(state),"ORIGINAL_FIBER_FORCE")
                if abs(tendon-fiber)>p3.FIBER_FORCE_EQ_FMAX_FRACTION*fmax[mi]:
                    raise ValueError("ORIGINAL_TENDON_FIBER_NOT_IN_EQUILIBRIUM")
                if tendon<0:
                    raise ValueError("NEGATIVE_ORIGINAL_MUSCLE_FORCE")
                src_f[ai,p,mi]=tendon
                held=finite_number(mu.getActivation(state),"ORIGINAL_HELD_ACTIVATION")
                if held<0 or held>1:
                    raise ValueError("BAD_ORIGINAL_HELD_ACTIVATION")
                actid,actadr=aids[mi]
                data.act[actadr]=held
                cls=getattr(opensim,mu.getConcreteClassName()).safeDownCast(mu)
                if mu.getFiberLength(state)<=cls.getMinimumFiberLength():
                    clamped_but_equilibrated+=1
            mujoco.mj_forward(native,data)
            r,rows=mc.equality_residual(native,data)
            res_max=max(res_max,finite_number(r,"ACTIVATED_NATIVE_EQ"))
            if rows!=n_active_eq or res_max>EQ_LIMIT:
                raise ValueError("ACTIVATED_NATIVE_EQUALITY_FAILURE")
            for mi,(aid,_) in enumerate(aids):
                val=-finite_number(data.actuator_force[aid],"NATIVE_MUSCLE_FORCE")
                if val<0:
                    raise ValueError("NEGATIVE_NATIVE_MUSCLE_FORCE")
                mj_f[ai,p,mi]=val
    stage("aggregation")
    if summarizer is None:
        summarizer=summarize_torque
    result=summarizer(src_f,mj_f,src_ma,mj_ma,src_10,mj_10,cohort)
    result["source_qerr_max"]=qerr_max
    result["native_equality_residual_max"]=res_max
    result["active_native_equalities"]=n_active_eq
    result["source_equilibrium_failures"]=equilibrium_failures
    result["clamped_but_equilibrated_samples"]=clamped_but_equilibrated
    result["all_base_and_fd_perturbations_checked"]=perturb_and_nominal_checks
    return result


def run():
    import opensim
    import mujoco
    if "4.6" not in str(opensim.GetVersion()) or mujoco.__version__!="3.15.0":
        raise ValueError("WRONG_PINNED_NATIVE_ENGINE_VERSION")
    root_str=os.environ.get(p0.SOURCE_ROOT_ENV)
    if not root_str:
        raise ValueError("PUBLIC_SOURCE_ROOT_NOT_MOUNTED")
    root=Path(root_str)
    model_info=next((x for x in p0.MODELS if x[0]==MODEL),None)
    if model_info is None:
        raise ValueError("FROZEN_ORIGINAL_SOURCE_NOT_IN_PUBLIC_LIST")
    name,blob,size=model_info
    path=root/"Models"/"Rajagopal"/(name+".osim")
    stage("source_identity")
    if path.stat().st_size!=size or p0.model_git_sha1(path)!=blob:
        raise ValueError("ORIGINAL_PUBLIC_MODEL_BLOB_MISMATCH")
    stage("source_topology")
    preliminary=opensim.Model(str(path))
    preliminary.initSystem()
    if (preliminary.getBodySet().getSize(),preliminary.getJointSet().getSize(),
            preliminary.getCoordinateSet().getSize(),
            preliminary.getMuscles().getSize())!=(22,22,39,80):
        raise ValueError("WRONG_2023_PUBLIC_MODEL_TOPOLOGY")
    if abs(sum(preliminary.getBodySet().get(i).getMass() for i in range(22)) -
           BODY_MASS_KG)>1e-5:
        raise ValueError("WRONG_ORIGINAL_BODY_MASS")
    with tempfile.TemporaryDirectory(prefix="public_d4b4_joint_moments_") as dirname:
        folder=Path(dirname)
        output=folder/"stage123"
        stage("stage3_conversion")
        rc=p0.converter_command(["convert",str(path),str(output),
                                 "--geometry",str(path.parent/"Geometry"),
                                 "--steps","1","2","3"],timeout=7200)
        if rc:
            raise ValueError("PINNED_STAGE3_CONVERSION_NOT_COMPLETED")
        native_xml=output/(name+"_cvt3.xml")
        if not native_xml.is_file():
            raise ValueError("MISSING_FITTED_STAGE3_MUSCLE_MODEL")
        stage("stage3_native_compilation")
        context,aids,fmax=setup_full_model(path,native_xml)
        stage("joint_muscle_mapping")
        stage("core_moment_measure")
        core=measure_cohort(context,aids,fmax,p0.CORE_KNEES,p0.CORE_HIPS,"core")
        stage("extension_moment_measure")
        high=measure_cohort(context,aids,fmax,p0.EXTRA_KNEES,p0.EXTRA_HIPS,"2023_only")
        okay=core["status"]==STATUS and high["status"]==STATUS
        return {
            "experiment":"D4B4",
            "model":"RajagopalLaiUhlrich2023",
            "original_public_model_commit":p0.SOURCE_COMMIT,
            "converter_commit":p0.CONVERTER_COMMIT,
            "full_stage3_fitted":True,
            "core":core,
            "beyond_120deg":high,
            "source_native_total_joint_torque_comparisons":
                core["source_native_joint_moment_cells"] +
                high["source_native_joint_moment_cells"],
            "status":STATUS if okay else "TORQUE_SCREEN_INVALID_FD",
            "muscle_derived_torque_accuracy_pass":False,
            "dynamic_sts_validated":False,
            "clinical_or_device_safety_go":False,
            "private_sources_used":False,
        }


def main():
    try:
        r=run()
    except Exception as exc:
        # Never publish original/converted XML, confidential source arrays,
        # arbitrary exception text or Python stacktraces in public CI logs.
        print("D4B4_TORQUE_FINAL",json.dumps({
            "status":"ERROR","failure_stage":STAGE,
            "error_type":type(exc).__name__}))
        return 1
    print("D4B4_TORQUE_AGGREGATE",json.dumps(r,sort_keys=True))
    print("D4B4_TORQUE_FINAL",r["status"],
          "clinical_validation=false","dynamic_STS_validated=false")
    return 0 if r["status"]==STATUS else 1


if __name__=="__main__":
    sys.exit(main())
