"""D4B8: transfer D4B7's *unchanged* high-flexion top five to 12 D4B5 poses.

The exact same original public OpenSim2023 and native stage3 MuJoCo mechanics
are measured. All source/converted models and detailed muscle samples stay
ephemeral in GitHub CI; ONLY fixed aggregate outcomes are emitted.
This is selection-pose holdout, NOT an independent converter-training holdout
or a real physical correction to the model.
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
from lab import d4b5_highflex_knee_hip_grid as b5
from lab import d4b6_torque_error_attribution as b6
from lab import d4b7_geometry_concentration as b7

MODEL = "RajagopalLaiUhlrich2023"
STATUS = "HOLDOUT_VALID_MEASURED"
HYPOTHESIS_FRACTION = .80
ACTIVATION_INDEX = 3  # frozen a=1
TOP_K = 5
N_MUSCLES = 80
N_ROWS = 3
POSES_PER_ROW = 4
REPLAY_TOL_NM = .25
REPLAY_SHARE_TOL = .005
IDENTITY_TOL_NM = 1e-8
D4B7_REFERENCE = {
    "knee_angle_r": {
        "selection_top5_share":.997297404103147,
        "selection_counterfactual_rms_Nm":1.2892800156921056,
        "selection_total_rms_Nm":129.4938188,
    },
    "knee_angle_l": {
        "selection_top5_share":.997287013048104,
        "selection_counterfactual_rms_Nm":.9980384761427287,
        "selection_total_rms_Nm":130.0104343,
    },
}
STAGE = "preflight"
ALLOWED_STAGES = {
    "source_identity", "source_topology", "stage3_conversion",
    "stage3_compile", "training_selection", "frozen_replay",
    "eval_hip_row_1", "eval_hip_row_2", "eval_hip_row_3", "pooled_analysis",
    "completed",
}


def stage(value):
    global STAGE
    if value not in ALLOWED_STAGES:
        raise ValueError("UNFROZEN_D4B8_STAGE")
    STAGE = value


def validate_heldout_pose_grid():
    """Guarantee a predeclared 12-state grid without training-pose overlap."""
    rows=b5.symmetric_grid()
    if len(rows)!=N_ROWS or any(len(k)!=POSES_PER_ROW or
                                len(h)!=POSES_PER_ROW for k,h in rows):
        raise ValueError("INVALID_FROZEN_12_STATE_GRID")
    train={
        (kr,kl,hr,hl)
        for (kr,kl),(hr,hl) in zip(p0.EXTRA_KNEES,p0.EXTRA_HIPS)
    }
    evals=[]
    for knees,hips in rows:
        evals.extend((kr,kl,hr,hl) for (kr,kl),(hr,hl) in zip(knees,hips))
    if len(evals)!=12 or len(set(evals))!=12 or train & set(evals):
        raise ValueError("TRAIN_EVALUATION_POSE_LEAKAGE")
    return rows


def fixed_top5_from_training(sf,nf,rs,rm):
    """Selection uses only the exact prior two training states and a=1.

    Returns muscle indices solely in transient RAM, never in public output.
    """
    s=np.asarray(sf,dtype=float);n=np.asarray(nf,dtype=float)
    a=np.asarray(rs,dtype=float);b=np.asarray(rm,dtype=float)
    if s.shape!=(4,2,80) or n.shape!=s.shape or a.shape!=(2,80,4) or b.shape!=a.shape:
        raise ValueError("INVALID_FROZEN_TRAINING_SHAPES")
    if any(not np.all(np.isfinite(v)) for v in (s,n,a,b)):
        raise ValueError("NONFINITE_SELECTION_TENSORS")
    x=n[ACTIVATION_INDEX,:,:,None]*(b-a)[None,:,:,:]
    selection={}
    for joint in D4B7_REFERENCE:
        j=b4.COORDINATES.index(joint)
        score=np.abs(x[:,:, :,j]).sum(axis=1)[0]  # 2-pose aggregate per 80 muscles
        if not math.isfinite(float(np.sum(score))) or float(np.sum(score))<=0:
            raise ValueError("NO_SELECTION_GEOMETRY_SIGNAL")
        selected=np.argsort(-score,kind="stable")[:TOP_K]
        if len(set(selected.tolist()))!=TOP_K:
            raise ValueError("INCOMPLETE_FROZEN_TOP5")
        selection[joint]=selected
    return selection


def holdout_metrics(sf,nf,rs,rm,fixed,cohort):
    """No ranking on evaluation states for selection or counterfactual.

    sf,nf: [4,pose,80], rs,rm: [pose,80,4]; fixed maps each knee
    to frozen top-five indices identified on *two different* poses.
    """
    sf=np.asarray(sf,dtype=float)
    nf=np.asarray(nf,dtype=float)
    rs=np.asarray(rs,dtype=float)
    rm=np.asarray(rm,dtype=float)
    if (sf.ndim!=3 or sf.shape[0]!=4 or sf.shape[2]!=N_MUSCLES or
            sf.shape[1] not in (4,12) or nf.shape!=sf.shape or
            rs.shape!=(sf.shape[1],N_MUSCLES,4) or rm.shape!=rs.shape):
        raise ValueError("INVALID_HELDOUT_FULL_MUSCLE_COVERAGE")
    if any(not np.all(np.isfinite(v)) for v in (sf,nf,rs,rm)):
        raise ValueError("NONFINITE_HELDOUT_GEOMETRY_OR_FORCES")
    if np.min(sf)<0 or np.min(nf)<0:
        raise ValueError("NEGATIVE_HELDOUT_MUSCLE_FORCE")
    if set(fixed)!=set(D4B7_REFERENCE):
        raise ValueError("MISSING_FROZEN_KNEE_SELECTION")
    out={}
    for knee in D4B7_REFERENCE:
        j=b4.COORDINATES.index(knee)
        chosen=np.asarray(fixed[knee],dtype=int)
        if (chosen.shape!=(TOP_K,) or np.any(chosen<0) or
                np.any(chosen>=N_MUSCLES) or len(set(chosen.tolist()))!=TOP_K):
            raise ValueError("INVALID_UNCHANGED_TOP5_SELECTION")
        native_f=nf[ACTIVATION_INDEX]
        original_f=sf[ACTIVATION_INDEX]
        source_r=rs[:,:,j]
        native_r=rm[:,:,j]
        geometry_per_muscle=native_f*(native_r-source_r)
        abs_geometry=np.abs(geometry_per_muscle)
        denom=float(np.sum(abs_geometry))
        if not math.isfinite(denom) or denom<=0:
            raise ValueError("NO_HELDOUT_GEOMETRY_ERROR_SIGNAL")
        fraction=float(np.sum(abs_geometry[:,chosen])/denom)
        original_net=np.sum(original_f*source_r,axis=1)
        native_net=np.sum(native_f*native_r,axis=1)
        actual=native_net-original_net
        corr=np.sum(geometry_per_muscle[:,chosen],axis=1)
        cf=actual-corr
        explicit=native_r.copy()
        explicit[:,chosen]=source_r[:,chosen]
        cf_direct=np.sum(native_f*explicit,axis=1)-original_net
        resid=float(np.max(np.abs(cf-cf_direct)))
        if not math.isfinite(resid) or resid>IDENTITY_TOL_NM:
            raise ValueError("COUNTERFACTUAL_FORCE_GEOMETRY_IDENTITY_FAIL")
        g_before=np.sum(geometry_per_muscle,axis=1)
        g_after=g_before-corr
        scores=np.sum(abs_geometry,axis=0)
        new_best=set(np.argsort(-scores,kind="stable")[:TOP_K].tolist())
        overlap=len(new_best & set(chosen.tolist()))
        baseline=float(np.sqrt(np.mean(actual**2)))
        adjusted=float(np.sqrt(np.mean(cf**2)))
        out[knee]={
            "poses":int(sf.shape[1]),
            "fixed_training_top5_share_of_absolute_geometry_error":round(fraction,8),
            "all80_abs_geometry_contributions_sum_Nm":round(denom,7),
            "training_top5_overlap_with_evaluation_top5_diagnostic":overlap,
            "original_source_net_torque_rms_Nm":round(float(np.sqrt(np.mean(original_net**2))),7),
            "original_native_total_net_error_rms_Nm":round(baseline,7),
            "frozen_five_arm_replacement_residual_rms_Nm":round(adjusted,7),
            "frozen_five_replacement_reduction_pct":
                round(100*(baseline-adjusted)/baseline,5) if baseline>0 else None,
            "geometry_only_net_error_rms_Nm":round(float(np.sqrt(np.mean(g_before**2))),7),
            "geometry_only_net_residual_rms_Nm":
                round(float(np.sqrt(np.mean(g_after**2))),7),
            "max_algebraic_identity_residual_Nm":resid,
        }
    return out


def frozen_reference_validation(reference, selected, report):
    """A fixed replay gate; never retrospectively retune for favorable results."""
    if reference.get("status")!=b6.STATUS or reference.get("poses")!=2:
        raise ValueError("UNVERIFIED_ORIGINAL_HIGHFLEX_REFERENCE")
    if set(selected)!=set(D4B7_REFERENCE) or set(report)!=set(D4B7_REFERENCE):
        raise ValueError("INCOMPLETE_TRAINING_KNEES")
    for knee,expected in D4B7_REFERENCE.items():
        native_err=reference["joint_moments"]["a1"][knee]["net_error_rms_Nm"]
        row=report[knee]
        if abs(native_err-expected["selection_total_rms_Nm"])>REPLAY_TOL_NM:
            raise ValueError("D4B4_HIGHFLEX_TORQUE_BASELINE_NOT_REPRODUCED")
        if abs(row["5"]["absolute_share"]-expected["selection_top5_share"])>REPLAY_SHARE_TOL:
            raise ValueError("D4B7_HIGHFLEX_TOP5_SHARE_NOT_REPRODUCED")
        if abs(row["5"]["counterfactual_net_rms_Nm"]-
               expected["selection_counterfactual_rms_Nm"])>REPLAY_TOL_NM:
            raise ValueError("D4B7_TOP5_COUNTERFACTUAL_NOT_REPRODUCED")
        a=np.asarray(selected[knee],dtype=int)
        if a.shape!=(5,) or len(set(a.tolist()))!=5:
            raise ValueError("NONFROZEN_TOP5_SELECTION")
    return True


def run():
    import opensim
    import mujoco

    if "4.6" not in str(opensim.GetVersion()) or mujoco.__version__!="3.15.0":
        raise ValueError("WRONG_SOURCE_NATIVE_ENGINE_VERSION")
    root_str=os.environ.get(p0.SOURCE_ROOT_ENV)
    if not root_str:
        raise ValueError("MISSING_ORIGINAL_PUBLIC_SOURCE_ROOT")
    root=Path(root_str)
    model_info=next((x for x in p0.MODELS if x[0]==MODEL),None)
    if model_info is None:
        raise ValueError("PINNED_2023_MODEL_NOT_FOUND")
    name,blob,size=model_info
    path=root/"Models"/"Rajagopal"/(name+".osim")
    stage("source_identity")
    if path.stat().st_size!=size or p0.model_git_sha1(path)!=blob:
        raise ValueError("PUBLIC_SOURCE_SHA1_OR_SIZE_MISMATCH")
    stage("source_topology")
    source=opensim.Model(str(path))
    source.initSystem()
    if (source.getBodySet().getSize(),source.getJointSet().getSize(),
            source.getCoordinateSet().getSize(),
            source.getMuscles().getSize())!=(22,22,39,80):
        raise ValueError("PUBLIC_ORIGINAL_SOURCE_MODEL_TOPOLOGY")
    rows=validate_heldout_pose_grid()
    with tempfile.TemporaryDirectory(prefix="parkour_public_d4b8_") as dirname:
        output=Path(dirname)/"stage123"
        stage("stage3_conversion")
        rc=p0.converter_command(["convert",str(path),str(output),
                                 "--geometry",str(path.parent/"Geometry"),
                                 "--steps","1","2","3"],timeout=7200)
        if rc:
            raise ValueError("FULL_PINNED_STAGE3_CONVERSION_UNSUCCESSFUL")
        native_xml=output/(name+"_cvt3.xml")
        if not native_xml.is_file():
            raise ValueError("FITTED_STAGE3_XML_NOT_CREATED")
        stage("stage3_compile")
        context,aids,fmax=b4.setup_full_model(path,native_xml)
        selection={}
        reference_report={}
        stage("training_selection")

        def training_summarizer(sf,nf,rs,rm,rs10,rm10,cohort):
            result=b6.summarize_attribution(sf,nf,rs,rm,rs10,rm10,cohort)
            if result["status"]!=b6.STATUS or cohort!="2023_only":
                raise ValueError("TRAINING_REPLAY_SOURCE_INVALID")
            stats,_=b7.concentration(sf,nf,rs,rm)
            selected=fixed_top5_from_training(sf,nf,rs,rm)
            for knee in D4B7_REFERENCE:
                selection[knee]=selected[knee]
                reference_report[knee]=stats[knee]
            return result

        training=b4.measure_cohort(
            context,aids,fmax,p0.EXTRA_KNEES,p0.EXTRA_HIPS,
            "2023_only",summarizer=training_summarizer)
        stage("frozen_replay")
        frozen_reference_validation(training,selection,reference_report)
        # No rank changes from here onward. All other states are evaluation.
        tensors=[]
        evaluation_rows=[]
        for i,(knees,hips) in enumerate(rows):
            stage(("eval_hip_row_1","eval_hip_row_2","eval_hip_row_3")[i])
            captured={}
            def holdout_summarizer(sf,nf,rs,rm,rs10,rm10,cohort):
                result=b6.summarize_attribution(sf,nf,rs,rm,rs10,rm10,cohort)
                if result["status"]!=b6.STATUS or cohort!="highflex_grid":
                    raise ValueError("HELDOUT_NATIVE_NUMERIC_GATES_INVALID")
                # Do not log, serialize or persist any source per-muscle arrays.
                captured["arrays"]=tuple(np.asarray(v).copy() for v in (sf,nf,rs,rm))
                return result
            measured=b4.measure_cohort(
                context,aids,fmax,knees,hips,"highflex_grid",
                summarizer=holdout_summarizer)
            if (measured["source_equilibrium_failures"]!=0 or
                    measured["poses"]!=POSES_PER_ROW or
                    measured["status"]!=b6.STATUS or
                    "arrays" not in captured):
                raise ValueError("MISSING_OR_INVALID_HOLDOUT_COHORT")
            sf,nf,rs,rm=captured["arrays"]
            metrics=holdout_metrics(sf,nf,rs,rm,selection,f"hip_row_{i+1}")
            evaluation_rows.append({
                "hip_rad":b5.HIP_GRID[i],"knee_rad":list(b5.KNEE_GRID),
                "poses":4,"knee":metrics,
                "original_fd_h_vs_10h_consistency_fraction":
                    measured["original_fd_h_vs_10h_consistency_fraction"],
                "native_fd_h_vs_10h_consistency_fraction":
                    measured["native_fd_h_vs_10h_consistency_fraction"],
                "source_qerr_max":measured["source_qerr_max"],
                "native_equality_residual_max":measured["native_equality_residual_max"],
                "source_equilibrium_failures":measured["source_equilibrium_failures"],
            })
            tensors.append((sf,nf,rs,rm))
        stage("pooled_analysis")
        if len(evaluation_rows)!=N_ROWS or len(tensors)!=N_ROWS:
            raise ValueError("NOT_ALL_12_FROZEN_EVALUATION_POSES_MEASURED")
        s_all=np.concatenate([t[0] for t in tensors],axis=1)
        n_all=np.concatenate([t[1] for t in tensors],axis=1)
        rs_all=np.concatenate([t[2] for t in tensors],axis=0)
        rm_all=np.concatenate([t[3] for t in tensors],axis=0)
        pooled=holdout_metrics(s_all,n_all,rs_all,rm_all,selection,"all_12_states")
        supported=all(
            pooled[k]["fixed_training_top5_share_of_absolute_geometry_error"]
            >= HYPOTHESIS_FRACTION for k in D4B7_REFERENCE
        )
        stage("completed")
        return {
            "experiment":"D4B8","status":STATUS,
            "hypothesis":"FROZEN_TOP5_GEOMETRY_CONCENTRATION_ON_12_NEW_STATES",
            "hypothesis_threshold_fraction":HYPOTHESIS_FRACTION,
            "hypothesis_result":"SUPPORTED" if supported else "NOT_SUPPORTED",
            "selection_pose_count":2,
            "evaluation_pose_count":int(s_all.shape[1]),
            "evaluation_muscles":80,
            "original_model":"RajagopalLaiUhlrich2023",
            "original_source_commit":p0.SOURCE_COMMIT,
            "public_converter_commit":p0.CONVERTER_COMMIT,
            "prior_D4B4_D4B7_baseline_reproduced":True,
            "same_five_selected_only_from_original_2_poses":True,
            "full_stage3_fitted":True,
            "pooled_12_evaluation":pooled,
            "three_original_hip_rows":evaluation_rows,
            "converter_training_heldout":False,
            "actual_converter_corrected":False,
            "clinical_or_wearable_go":False,
            "dynamic_STS_validated":False,
            "private_sources_used":False,
        }


def main():
    try:
        result=run()
    except Exception as exc:
        # Never leak source XML, per-muscle identities, detailed error arrays.
        print("D4B8_HOLDOUT_FINAL",json.dumps({
            "status":"ERROR","failure_stage":STAGE,
            "error_type":type(exc).__name__}))
        return 1
    print("D4B8_HOLDOUT_AGGREGATE",json.dumps(result,sort_keys=True,allow_nan=False))
    print("D4B8_HOLDOUT_FINAL",result["status"],result["hypothesis_result"],
          "clinical_validation=false","dynamic_STS_validated=false")
    return 0 if result["status"]==STATUS else 1


if __name__=="__main__":
    sys.exit(main())
