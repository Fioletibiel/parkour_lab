"""D4B6: decomposed source-native static muscle torque error, original 2023.

Uses ephemeral original public OpenSim/MuJoCo model with full pinned stage3
fit. Exact algebraic identity and D4B4 baseline replay gates predeclared.
Only aggregate diagnostics are emitted; no raw muscle arrays, XML or private data.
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
from lab import d4b4_static_joint_moments as b4

MODEL = "RajagopalLaiUhlrich2023"
STATUS = "ATTRIBUTION_VALID_MEASURED"
BASELINE_REPLAY_TOL_NM = .25
IDENTITY_RESIDUAL_TOL_NM = 1e-8
PRIOR_D4B4_KNEE_RMS = {
    "core": {"knee_angle_r": 22.1649337,
             "knee_angle_l": 24.3876524},
    "2023_only": {"knee_angle_r": 129.4938188,
                  "knee_angle_l": 130.0104343},
}
STAGE = "preflight"


def stage(name):
    global STAGE
    allowed = {
        "original_public_identity", "source_topology", "stage3_conversion",
        "fitted_model_compile", "muscle_mapping", "core_decomposition",
        "highflex_decomposition", "replay_gate", "completed",
    }
    if name not in allowed:
        raise ValueError("UNFROZEN_DIAGNOSTIC_STAGE")
    STAGE = name


def _stats(values):
    """Finite scalar stats for an array of per-pose torque errors (Nm)."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or x.size not in (2,4) or not np.all(np.isfinite(x)):
        raise ValueError("INVALID_ERROR_DISTRIBUTION")
    return {
        "mean_signed_Nm":round(float(np.mean(x)),7),
        "rms_Nm":round(float(np.sqrt(np.mean(x*x))),7),
        "max_abs_Nm":round(float(np.max(np.abs(x))),7),
        "rms_Nm_per_kg":round(float(np.sqrt(np.mean(x*x))/b4.BODY_MASS_KG),8),
    }


def summarize_attribution(src_force,native_force,src_arm,native_arm,
                          src_arm_10h,native_arm_10h,cohort):
    """Compare exact force and geometry contributions without causal overclaim."""
    baseline = b4.summarize_torque(
        src_force,native_force,src_arm,native_arm,
        src_arm_10h,native_arm_10h,cohort)
    if baseline["status"] != b4.STATUS:
        raise ValueError("INVALID_ORIGINAL_D4B4_TORQUE_BASELINE")
    sf=np.asarray(src_force,dtype=float)
    nf=np.asarray(native_force,dtype=float)
    rs=np.asarray(src_arm,dtype=float)
    rm=np.asarray(native_arm,dtype=float)
    if not (sf.shape[0] == 4 and sf.shape[-1] == 80
            and nf.shape == sf.shape and rs.shape == (sf.shape[1],80,4)
            and rm.shape == rs.shape):
        raise ValueError("INCOMPLETE_FORCE_MOMENT_TENSOR")
    delta_force = np.einsum("apm,pmj->apj",nf-sf,rs)
    delta_geometry = np.einsum("apm,pmj->apj",nf,rm-rs)
    src_net = np.einsum("apm,pmj->apj",sf,rs)
    native_net = np.einsum("apm,pmj->apj",nf,rm)
    total_error = native_net - src_net
    residual = float(np.max(np.abs(total_error-(delta_force+delta_geometry))))
    if not math.isfinite(residual) or residual>IDENTITY_RESIDUAL_TOL_NM:
        raise ValueError("FORCE_GEOMETRY_DECOMPOSITION_IDENTITY_NOT_SATISFIED")
    force_abs_sum=np.sum(np.abs((nf-sf)[:,:,:,None]*rs[None,:,:,:]),axis=2)
    geometry_abs_sum=np.sum(np.abs(nf[:,:,:,None]*(rm-rs)[None,:,:,:]),axis=2)
    full_abs_sum=np.sum(np.abs(
        nf[:,:,:,None]*rm[None,:,:,:]-sf[:,:,:,None]*rs[None,:,:,:]),axis=2)

    attribution={}
    for ai, activation in enumerate(b4.ACTIVATIONS):
        joints={}
        for j,coord in enumerate(b4.COORDINATES):
            f=_stats(delta_force[ai,:,j])
            g=_stats(delta_geometry[ai,:,j])
            t=_stats(total_error[ai,:,j])
            f_rms=f["rms_Nm"]
            g_rms=g["rms_Nm"]
            denom=f_rms+g_rms
            ratio=(g_rms/denom if denom>0 else 0.)
            joints[coord]={
                "force_only_error":f,
                "geometry_only_error":g,
                "total_error":t,
                "geometry_rms_magnitude_ratio_not_variance_share":
                    round(float(ratio),7),
                "sum_abs_force_contribution_error_mean_Nm":
                    round(float(np.mean(force_abs_sum[ai,:,j])),7),
                "sum_abs_geometry_contribution_error_mean_Nm":
                    round(float(np.mean(geometry_abs_sum[ai,:,j])),7),
                "sum_abs_total_contribution_error_mean_Nm":
                    round(float(np.mean(full_abs_sum[ai,:,j])),7),
                "sum_abs_force_contribution_error_max_Nm":
                    round(float(np.max(force_abs_sum[ai,:,j])),7),
                "sum_abs_geometry_contribution_error_max_Nm":
                    round(float(np.max(geometry_abs_sum[ai,:,j])),7),
                "sum_abs_total_contribution_error_max_Nm":
                    round(float(np.max(full_abs_sum[ai,:,j])),7),
            }
        attribution[f"a{activation:g}"]=joints
    baseline["attribution"]=attribution
    baseline["force_geometry_identity_max_abs_residual_Nm"]=residual
    baseline["force_geometry_decomposition_proven"]=True
    baseline["status"]=STATUS
    baseline["joint_torque_accuracy_pass"]="NOT_ESTABLISHED"
    return baseline


def replay_prior_b4(output):
    """Reject changed conversion/pose code and floating-point sign regressions."""
    for cohort, joints in PRIOR_D4B4_KNEE_RMS.items():
        key="core" if cohort=="core" else "beyond_120deg"
        r=output[key]
        if r["status"]!=STATUS:
            raise ValueError("NONVALID_D4B6_COHORT")
        for coordinate, expected in joints.items():
            measured=r["joint_moments"]["a1"][coordinate]["net_error_rms_Nm"]
            if abs(measured-expected)>BASELINE_REPLAY_TOL_NM:
                raise ValueError("ORIGINAL_D4B4_SIGNED_KNEE_MOMENT_NOT_REPRODUCED")
    return True


def run():
    import opensim
    import mujoco
    if "4.6" not in str(opensim.GetVersion()) or mujoco.__version__!="3.15.0":
        raise ValueError("UNPINNED_ENGINE_VERSION")
    root_str=os.environ.get(p0.SOURCE_ROOT_ENV)
    if not root_str:
        raise ValueError("MISSING_PUBLIC_OPEN_MODEL_SOURCE")
    original_root=Path(root_str)
    item=next((x for x in p0.MODELS if x[0]==MODEL),None)
    if item is None:
        raise ValueError("UNPINNED_PUBLIC_SOURCE_MODEL")
    name,blob,size=item
    source_path=original_root/"Models"/"Rajagopal"/(name+".osim")
    stage("original_public_identity")
    if (source_path.stat().st_size != size or
            p0.model_git_sha1(source_path)!=blob):
        raise ValueError("OFFICIAL_SOURCE_GIT_BLOB_INVALID")
    stage("source_topology")
    source=opensim.Model(str(source_path))
    source.initSystem()
    if (source.getBodySet().getSize(), source.getJointSet().getSize(),
            source.getCoordinateSet().getSize(),
            source.getMuscles().getSize())!=(22,22,39,80):
        raise ValueError("UNEXPECTED_SOURCE_BODY_JOINT_MUSCLE_TOPOLOGY")
    with tempfile.TemporaryDirectory(prefix="parkour_d4b6_public_original_") as folder:
        output=Path(folder)/"stages123"
        stage("stage3_conversion")
        rc=p0.converter_command(["convert",str(source_path),str(output),
                                 "--geometry",str(source_path.parent/"Geometry"),
                                 "--steps","1","2","3"],timeout=7200)
        if rc:
            raise ValueError("PINNED_PUBLIC_STAGE3_CONVERSION_INCOMPLETE")
        xml=output/(name+"_cvt3.xml")
        if not xml.is_file():
            raise ValueError("FITTED_NATIVE_STAGE3_NOT_CREATED")
        stage("fitted_model_compile")
        context,aids,fmax=b4.setup_full_model(source_path,xml)
        stage("muscle_mapping")
        stage("core_decomposition")
        core=b4.measure_cohort(context,aids,fmax,p0.CORE_KNEES,p0.CORE_HIPS,
                               "core",summarizer=summarize_attribution)
        stage("highflex_decomposition")
        high=b4.measure_cohort(context,aids,fmax,p0.EXTRA_KNEES,p0.EXTRA_HIPS,
                               "2023_only",summarizer=summarize_attribution)
        result={"experiment":"D4B6","model":MODEL,
                "source_commit":p0.SOURCE_COMMIT,
                "converter_commit":p0.CONVERTER_COMMIT,
                "full_stage3_fitted":True,"core":core,"beyond_120deg":high,
                "total_original_joint_moment_comparison_cells":
                    core["source_native_joint_moment_cells"]+
                    high["source_native_joint_moment_cells"],
                "status":STATUS,
                "scientific_torque_accuracy_pass":False,
                "dynamic_STS_validated":False,"clinical_or_hardware_go":False,
                "private_sources_used":False}
        stage("replay_gate")
        replay_prior_b4(result)
        result["previous_D4B4_net_knee_moment_rms_reproduced"]=True
        stage("completed")
        return result


def main():
    try:
        result=run()
    except Exception as exc:
        # Logs must not contain original source files, private assets,
        # converted native model paths, muscle names or raw arrays.
        print("D4B6_ATTRIBUTION_FINAL",json.dumps({
            "status":"ERROR","failure_stage":STAGE,
            "error_type":type(exc).__name__}))
        return 1
    print("D4B6_ATTRIBUTION_AGGREGATE",json.dumps(result,sort_keys=True))
    print("D4B6_ATTRIBUTION_FINAL",result["status"],
          "clinical_validation=false","dynamic_STS_validated=false")
    return 0


if __name__=="__main__":
    sys.exit(main())
