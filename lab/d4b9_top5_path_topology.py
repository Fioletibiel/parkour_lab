"""D4B9: anatomy-path class for D4B8's unchanged five knee torque-error muscles.

Original-public 2023 OpenSim XML and stage3 MuJoCo only; all original/derived
models remain transient in GitHub CI. Never export individual muscle names,
indices, geometry, forces or moment-arm arrays. Classify declared source wraps
and fixed-point topology, not actual wrap engagement or disease mechanisms.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from lab import d4b1_open_model_native as p0
from lab import d4b4_static_joint_moments as b4
from lab import d4b8_frozen_top5_holdout as b8

EXPECTED_MUSCLES = 80
EXPECTED_FIXED_PATH_POINTS = 288
EXPECTED_DECLARED_PATH_WRAPS = 46
EXPECTED_MUSCLES_WITH_WRAP = 42
EXPECTED_MOVING_PATH_POINTS = 0
EXPECTED_CONDITIONAL_PATH_POINTS = 0
HOLDOUT_SHARES = {"knee_angle_r": .99730699, "knee_angle_l": .99730707}
HOLDOUT_TORQUE_RMS_NM = {
    "knee_angle_r": 122.1134536,
    "knee_angle_l": 122.1132462,
}
SHARE_REPLAY_TOL = .005
TORQUE_REPLAY_TOL_NM = .5
STATUS = "TRIAGE_VALID_MEASURED"
STAGE = "preflight"
STAGES = {
    "read_public_source_model", "source_runtime_name_gate",
    "native_route_gate", "two_pose_original_selection",
    "twelve_pose_evaluation", "frozen_holdout_replay",
    "completed"
}


def stage(value):
    global STAGE
    if value not in STAGES:
        raise ValueError("UNDECLARED_TRIAGE_STAGE")
    STAGE = value


def runtime_muscle_names(context):
    """Actual p1.setup_model tuple contains original OpenSim MuscleSet at slot 5.

    Guard against treating context[0] (OpenSim Model) as an indexable tuple.
    """
    if not isinstance(context, tuple) or len(context)!=13:
        raise ValueError("INVALID_SOURCE_NATIVE_CONTEXT_TUPLE")
    muscles=context[5]
    if muscles.getSize()!=EXPECTED_MUSCLES:
        raise ValueError("ORIGINAL_NATIVE_MUSCLE_SET_SIZE_MISMATCH")
    names=[muscles.get(i).getName() for i in range(EXPECTED_MUSCLES)]
    if len(set(names))!=EXPECTED_MUSCLES or any(not x for x in names):
        raise ValueError("ORIGINAL_NATIVE_MUSCLE_NAMES_MISMATCH")
    return names


def public_source_path_topology(xml_path, runtime_names):
    """Only original official-public source XML, checked 80:80 original order."""
    tree=ET.parse(xml_path)
    root=tree.getroot()
    nodes=root.findall(".//Millard2012EquilibriumMuscle")
    names=[node.attrib.get("name") for node in nodes]
    if (len(names)!=EXPECTED_MUSCLES or
            len(set(names))!=EXPECTED_MUSCLES or
            names!=list(runtime_names)):
        raise ValueError("SOURCE_XML_RUNTIME_MUSCLE_NAME_ORDER_MISMATCH")
    features=[]
    for node in nodes:
        gp=node.find("GeometryPath")
        if gp is None:
            raise ValueError("ORIGINAL_MUSCLE_GEOMETRYPATH_ABSENT")
        fixed=len(gp.findall(".//PathPoint"))
        moving=len(gp.findall(".//MovingPathPoint"))
        conditional=len(gp.findall(".//ConditionalPathPoint"))
        wraps=len(gp.findall(".//PathWrap"))
        if fixed < 2 or wraps < 0:
            raise ValueError("UNEXPECTED_PUBLIC_MUSCLE_GEOMETRY_PATH")
        features.append({
            "fixed_path_points":int(fixed),
            "moving_path_points":int(moving),
            "conditional_path_points":int(conditional),
            "declared_path_wraps":int(wraps),
        })
    totals={
        "muscles":len(features),
        "fixed_path_points":sum(x["fixed_path_points"] for x in features),
        "moving_path_points":sum(x["moving_path_points"] for x in features),
        "conditional_path_points":sum(x["conditional_path_points"] for x in features),
        "declared_path_wraps":sum(x["declared_path_wraps"] for x in features),
        "muscles_with_declared_wrap":sum(x["declared_path_wraps"]>0 for x in features),
    }
    if totals != {
        "muscles":EXPECTED_MUSCLES,
        "fixed_path_points":EXPECTED_FIXED_PATH_POINTS,
        "moving_path_points":EXPECTED_MOVING_PATH_POINTS,
        "conditional_path_points":EXPECTED_CONDITIONAL_PATH_POINTS,
        "declared_path_wraps":EXPECTED_DECLARED_PATH_WRAPS,
        "muscles_with_declared_wrap":EXPECTED_MUSCLES_WITH_WRAP,
    }:
        raise ValueError("OFFICIAL_SOURCE_MUSCLE_PATH_TOPOLOGY_IDENTITY_GATE")
    return features,totals


def native_tendon_route_counts(context):
    """Route-element count is NOT the same thing as source wrap count."""
    native=context[6]
    tids=np.asarray(context[11],dtype=int)
    if tids.shape!=(EXPECTED_MUSCLES,) or len(set(tids.tolist()))!=EXPECTED_MUSCLES:
        raise ValueError("NATIVE_TENDON_NAME_MAPPING_INCOMPLETE")
    if not hasattr(native,"tendon_num") or np.any(tids<0):
        raise ValueError("NO_NATIVE_TENDON_ROUTE_ARRAY")
    route=np.asarray(native.tendon_num,dtype=int)
    if np.max(tids)>=route.size:
        raise ValueError("NATIVE_TENDON_ROUTE_INDEX_OUT_OF_BOUNDS")
    counts=route[tids]
    if np.any(counts<=0):
        raise ValueError("EMPTY_NATIVE_TENDON_ROUTE")
    return counts


def category_counts(features, native_route_counts, selected):
    """Pure source-free features summary, no muscle identities in result."""
    if len(features)!=EXPECTED_MUSCLES:
        raise ValueError("BAD_FEATURE_COVERAGE")
    route=np.asarray(native_route_counts,dtype=int)
    ids=np.asarray(selected,dtype=int)
    if (route.shape!=(EXPECTED_MUSCLES,) or
            ids.shape not in ((5,),(75,)) or
            len(set(ids.tolist()))!=ids.size or
            np.any(ids<0) or np.any(ids>=EXPECTED_MUSCLES) or
            np.any(route<=0)):
        raise ValueError("INVALID_DIAGNOSTIC_SOURCE_ROUTE_SELECTION")
    subset=[features[int(i)] for i in ids]
    wraps=np.array([p["declared_path_wraps"] for p in subset],dtype=int)
    fixed=np.array([p["fixed_path_points"] for p in subset],dtype=int)
    rr=route[ids]
    if np.any(wraps<0) or np.any(fixed<2):
        raise ValueError("INVALID_ORIGINAL_SOURCE_PATH_FEATURE")
    types={}
    for w,f in zip(wraps.tolist(),fixed.tolist()):
        key=f"declared_wraps_{w}_fixed_points_{f}"
        types[key]=types.get(key,0)+1
    return {
        "count":int(ids.size),
        "with_declared_wrap":int(np.count_nonzero(wraps)),
        "without_declared_wrap":int(np.count_nonzero(wraps==0)),
        "sum_declared_wraps":int(np.sum(wraps)),
        "min_declared_wraps":int(np.min(wraps)),
        "max_declared_wraps":int(np.max(wraps)),
        "sum_fixed_points":int(np.sum(fixed)),
        "min_fixed_points":int(np.min(fixed)),
        "max_fixed_points":int(np.max(fixed)),
        "native_route_elements_min":int(np.min(rr)),
        "native_route_elements_median":float(np.median(rr)),
        "native_route_elements_max":int(np.max(rr)),
        "path_topology_classes":dict(sorted(types.items())),
    }


def classify_fixed_top5(features, route_counts, fixed, sf,nf,rs,rm):
    """Pure diagnostic on pooled 12-source-pose tensors, selection UNCHANGED."""
    s=np.asarray(sf,dtype=float);n=np.asarray(nf,dtype=float)
    a=np.asarray(rs,dtype=float);b=np.asarray(rm,dtype=float)
    if (s.shape!=(4,12,80) or n.shape!=s.shape or
            a.shape!=(12,80,4) or b.shape!=a.shape or
            any(not np.all(np.isfinite(v)) for v in (s,n,a,b))):
        raise ValueError("INCOMPLETE_NONFINITE_12_POSE_MUSCLE_TENSORS")
    if len(features)!=80 or set(fixed)!=set(HOLDOUT_SHARES):
        raise ValueError("INCOMPLETE_ORIGINAL_STRUCTURAL_GATE")
    r=np.asarray(route_counts,dtype=int)
    if r.shape!=(80,) or np.any(r<=0):
        raise ValueError("INCOMPLETE_NATIVE_ROUTE_GATE")

    out={}
    allids=np.arange(80)
    for knee in HOLDOUT_SHARES:
        selected=np.asarray(fixed[knee],dtype=int)
        if selected.shape!=(5,) or len(set(selected.tolist()))!=5:
            raise ValueError("SELECTED_FIVE_NOT_FROZEN")
        others=np.array([i for i in range(80) if i not in set(selected.tolist())])
        if others.shape!=(75,):
            raise ValueError("OTHER_75_MUSCLES_INCOMPLETE")
        j=b4.COORDINATES.index(knee)
        g=np.abs(n[3]*(b[:,:,j]-a[:,:,j]))
        scores=g.sum(axis=0)
        denom=float(scores.sum())
        if denom<=0 or not math.isfinite(denom):
            raise ValueError("NO_ORIGINAL_SOURCE_NATIVE_GEOMETRY_SIGNAL")
        selected_sum=float(scores[selected].sum())
        wrapped=np.array([f["declared_path_wraps"]>0 for f in features],dtype=bool)
        wrapped_all=float(scores[wrapped].sum())
        wrapped_selected=float(scores[selected[wrapped[selected]]].sum())
        share=selected_sum/denom
        if abs(share-HOLDOUT_SHARES[knee])>SHARE_REPLAY_TOL:
            raise ValueError("D4B8_FROZEN_SELECTED_FIVE_SHARE_NOT_REPRODUCED")
        if not (0<=wrapped_selected<=selected_sum<=denom and 0<=wrapped_all<=denom):
            raise ValueError("INVALID_GROUPED_SOURCE_WRAP_SHARE")
        out[knee]={
            "selected_five":category_counts(features,r,selected),
            "unselected_seventy_five":category_counts(features,r,others),
            "fixed_five_share_of_all80_abs_geometry_error":round(share,8),
            "wrapped_source_muscles_share_of_all80_abs_geometry_error":
                round(wrapped_all/denom,8),
            "wrapped_selected_five_share_of_all80_abs_geometry_error":
                round(wrapped_selected/denom,8),
            "wrapped_selected_five_share_within_selected_five_abs_geometry_error":
                round(wrapped_selected/selected_sum,8),
            "source_geometry_contribution_fraction_for_each_frozen_rank_anonymous":
                [round(float(scores[i]/denom),8) for i in selected],
        }
    first=set(np.asarray(fixed["knee_angle_r"],dtype=int).tolist())
    second=set(np.asarray(fixed["knee_angle_l"],dtype=int).tolist())
    return {
        "selected_five_right_left_overlap":len(first&second),
        "by_joint":out,
        "full_80_muscle_names_not_disclosed":True,
    }


def run():
    # Keep D4B8 original frozen validated mechanics intact. This is diagnostic
    # instrumentation only and original functions restored in finally.
    original_setup=b4.setup_full_model
    original_choose=b8.fixed_top5_from_training
    original_heldout=b8.holdout_metrics
    state={}
    stage("read_public_source_model")

    def instrument_setup(source_path,native_xml):
        context,aids,fmax=original_setup(source_path,native_xml)
        names=runtime_muscle_names(context)
        stage("source_runtime_name_gate")
        features,totals=public_source_path_topology(source_path,names)
        state["features"]=features
        state["source_totals"]=totals
        stage("native_route_gate")
        state["route_counts"]=native_tendon_route_counts(context)
        return context,aids,fmax

    def instrument_choose(sf,nf,rs,rm):
        stage("two_pose_original_selection")
        selected=original_choose(sf,nf,rs,rm)
        state["fixed"]={k:np.asarray(v,dtype=int).copy() for k,v in selected.items()}
        return selected

    def instrument_holdout(sf,nf,rs,rm,fixed,cohort):
        result=original_heldout(sf,nf,rs,rm,fixed,cohort)
        if cohort=="all_12_states":
            stage("twelve_pose_evaluation")
            state["triage"]=classify_fixed_top5(
                state["features"],state["route_counts"],state["fixed"],
                sf,nf,rs,rm)
        return result

    b4.setup_full_model=instrument_setup
    b8.fixed_top5_from_training=instrument_choose
    b8.holdout_metrics=instrument_holdout
    try:
        # D4B8's reference-playback gate, 12 new pose measurements and
        # validity checks are reused exactly; no secondary native converter.
        result=b8.run()
    finally:
        b4.setup_full_model=original_setup
        b8.fixed_top5_from_training=original_choose
        b8.holdout_metrics=original_heldout

    stage("frozen_holdout_replay")
    if (result["status"]!=b8.STATUS or
            result["hypothesis_result"]!="SUPPORTED" or
            result["evaluation_pose_count"]!=12 or
            not result["prior_D4B4_D4B7_baseline_reproduced"] or
            not result["same_five_selected_only_from_original_2_poses"] or
            "triage" not in state or "source_totals" not in state):
        raise ValueError("D4B8_SCIENTIFIC_BASELINE_OR_VALIDITY_GATE_FAILED")
    for knee,expected in HOLDOUT_TORQUE_RMS_NM.items():
        measured=result["pooled_12_evaluation"][knee][
            "original_native_total_net_error_rms_Nm"]
        if abs(measured-expected)>TORQUE_REPLAY_TOL_NM:
            raise ValueError("D4B8_POOLED_KNEE_TORQUE_NOT_REPRODUCED")
    stage("completed")
    return {
        "experiment":"D4B9","status":STATUS,
        "original_source_topology_totals":state["source_totals"],
        "topology_diagnostics":state["triage"],
        "original_source_public":True,
        "full_fitted_stage3":True,
        "d4b8_frozen_five_12_pose_result_reproduced":True,
        "mechanistic_converter_fault_proven":False,
        "native_converter_modified":False,
        "independent_converter_fit_holdout":False,
        "clinical_or_wearable_go":False,
        "private_source_used":False,
    }


def main():
    try:
        result=run()
    except Exception as exc:
        # No model XML, named muscles, per-muscle indexed arrays or tracebacks
        # in public Actions output.
        print("D4B9_TOPOLOGY_FINAL",json.dumps({
            "status":"ERROR","failure_stage":STAGE,
            "error_type":type(exc).__name__}))
        return 1
    print("D4B9_TOPOLOGY_AGGREGATE",json.dumps(result,sort_keys=True,allow_nan=False))
    print("D4B9_TOPOLOGY_FINAL",result["status"],"converter_corrected=false",
          "clinical_validation=false")
    return 0 if result["status"]==STATUS else 1


if __name__=="__main__":
    sys.exit(main())
