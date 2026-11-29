"""D4B5 public-source-only knee/hip 12-state P1b path residual stress grid.

Reuses the validated D4B2 native length/FD methodology and stage2
source-native conversion. No third-party model XML, derived assets, detailed
muscle vectors or private Parkour data are printed, committed or uploaded.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile

from lab import d4b1_open_model_native as p0
from lab import d4b2_muscle_path_screen as p1
from lab import d4b2_stage2_path_comparison as p2

MODEL = "RajagopalLaiUhlrich2023"
KNEE_GRID = (1.95, 2.10, 2.25, 2.40)
HIP_GRID = (0.85, 1.20, 1.55)
BASELINE_STAGE1_EXTENSION_ERROR_MM = 9.44103028
BASELINE_STAGE2_EXTENSION_ERROR_MM = 9.44102371
BASELINE_TOLERANCE_MM = 0.01
SCREEN_STATUS = "SCREEN_VALID_MEASURED"
STAGE = "preflight"


def stage(value):
    global STAGE
    accepted = {"source_identity", "source_structure", "stage2_conversion",
                "muscle_mapping", "frozen_baseline", "hip_row_1",
                "hip_row_2", "hip_row_3", "aggregation"}
    if value not in accepted:
        raise ValueError("UNFROZEN_DIAGNOSTIC_STAGE")
    STAGE = value


def symmetric_grid():
    """Frozen 3x4 synthetic coordinate design, not learned from outcomes."""
    if len(KNEE_GRID) != 4 or len(HIP_GRID) != 3:
        raise ValueError("UNFROZEN_HIGHFLEX_GRID")
    if len(set(KNEE_GRID)) != 4 or len(set(HIP_GRID)) != 3:
        raise ValueError("DUPLICATE_HIGHFLEX_GRID_COORDINATE")
    if not all(0.0 < k - 1e-5 and k + 1e-5 < 2.4434609527920599
               for k in KNEE_GRID):
        raise ValueError("KNEE_OUTSIDE_ORIGINAL_LIMIT")
    if not all(-.52359878 < h - 1e-5 and h + 1e-5 < 2.0943951
               for h in HIP_GRID):
        raise ValueError("HIP_OUTSIDE_ORIGINAL_LIMIT")
    return tuple(
        (tuple((k, k) for k in KNEE_GRID),
         tuple((h, h) for _ in KNEE_GRID))
        for h in HIP_GRID
    )


def compare_rows(before, after, hip_row):
    """Reuse preregistered P1b paired error metrics and add aggregate labels."""
    result = p2.compare(before, after)
    result["hip_row"] = int(hip_row)
    result["knee_rad_min"] = KNEE_GRID[0]
    result["knee_rad_max"] = KNEE_GRID[-1]
    result["hip_rad"] = HIP_GRID[hip_row]
    return result


def run():
    import opensim
    import mujoco

    if mujoco.__version__ != "3.15.0" or "4.6" not in str(opensim.GetVersion()):
        raise ValueError("ORIGINAL_NATIVE_ENGINE_VERSIONS_MISMATCH")
    source_root = os.environ.get(p0.SOURCE_ROOT_ENV)
    if not source_root:
        raise ValueError("PUBLIC_SOURCE_ENV_NOT_AVAILABLE")
    selected = next((x for x in p0.MODELS if x[0] == MODEL), None)
    if selected is None:
        raise ValueError("PINNED_ORIGINAL_PUBLIC_MODEL_NOT_FOUND")
    name, blob, size = selected
    source_path = Path(source_root) / "Models" / "Rajagopal" / (name + ".osim")
    stage("source_identity")
    if source_path.stat().st_size != size or p0.model_git_sha1(source_path) != blob:
        raise ValueError("OFFICIAL_SOURCE_IDENTITY_MISMATCH")
    stage("source_structure")
    source = opensim.Model(str(source_path))
    source.initSystem()
    if (source.getBodySet().getSize(), source.getJointSet().getSize(),
            source.getCoordinateSet().getSize(),
            source.getMuscles().getSize()) != (22, 22, 39, 80):
        raise ValueError("ORIGINAL_PUBLIC_MODEL_TOPOLOGY_MISMATCH")
    rows = symmetric_grid()
    with tempfile.TemporaryDirectory(prefix="parkour_public_highflex_") as dirname:
        folder = Path(dirname) / "stage12"
        stage("stage2_conversion")
        rc = p0.converter_command(["convert", str(source_path), str(folder),
                                   "--geometry", str(source_path.parent / "Geometry"),
                                   "--steps", "1", "2"], timeout=2400)
        if rc:
            raise ValueError("PINNED_PUBLIC_STAGE2_CONVERSION_UNSUCCESSFUL")
        stage1 = folder / (MODEL + "_cvt1.xml")
        stage2 = folder / (MODEL + "_cvt2.xml")
        if not stage1.is_file() or not stage2.is_file():
            raise ValueError("MISSING_FITTED_STAGE2_MODEL_OUTPUT")
        stage("muscle_mapping")
        context1 = p1.setup_model(source_path, stage1)
        context2 = p1.setup_model(source_path, stage2)

        stage("frozen_baseline")
        b1 = p1.measure_cohort(context1, p0.EXTRA_KNEES, p0.EXTRA_HIPS, "original_highflex")
        b2 = p1.measure_cohort(context2, p0.EXTRA_KNEES, p0.EXTRA_HIPS, "original_highflex")
        if (b1["classification"] != SCREEN_STATUS or
                b2["classification"] != SCREEN_STATUS or
                abs(b1["path_length_abs_max_mm"] - BASELINE_STAGE1_EXTENSION_ERROR_MM)
                > BASELINE_TOLERANCE_MM or
                abs(b2["path_length_abs_max_mm"] - BASELINE_STAGE2_EXTENSION_ERROR_MM)
                > BASELINE_TOLERANCE_MM):
            raise ValueError("FROZEN_TWO_POSE_HIGHFLEX_BASELINE_NOT_REPRODUCED")

        all_rows = []
        for i, (knees, hips) in enumerate(rows):
            stage(("hip_row_1", "hip_row_2", "hip_row_3")[i])
            before = p1.measure_cohort(context1, knees, hips, "highflex_grid")
            after = p1.measure_cohort(context2, knees, hips, "highflex_grid")
            delta = compare_rows(before, after, i)
            all_rows.append({
                "hip_rad": HIP_GRID[i],
                "knee_rad": list(KNEE_GRID),
                "stage1": before,
                "stage2": after,
                "stage2_minus_stage1": delta,
            })
        stage("aggregation")
        if len(all_rows) != 3:
            raise ValueError("NOT_ALL_THREE_HIP_ROWS_MEASURED")
        if any(r["stage1"]["classification"] != SCREEN_STATUS or
               r["stage2"]["classification"] != SCREEN_STATUS for r in all_rows):
            raise ValueError("INVALID_SOURCE_NATIVE_MUSCLE_GRID")
        return {
            "experiment": "D4B5",
            "model": MODEL,
            "original_public_model_commit": p0.SOURCE_COMMIT,
            "original_public_converter_commit": p0.CONVERTER_COMMIT,
            "original_highflex_two_pose_baseline_reproduced": True,
            "new_grid_states": 12,
            "original_muscles": 80,
            "stage1_stage2_comparison_rows": all_rows,
            "status": SCREEN_STATUS,
            "absolute_path_accuracy_pass": False,
            "dynamic_sts_validated": False,
            "private_sources_used": False,
        }


def main():
    try:
        result = run()
    except Exception as exc:
        # Keep runtime error classification coarse: no detailed original-source
        # traceback, per-muscle path, XML or per-pose original arrays in public logs.
        print("D4B5_GRID_FINAL", json.dumps({
            "status": "ERROR", "failure_stage": STAGE,
            "error_type": type(exc).__name__}))
        return 1
    print("D4B5_GRID_AGGREGATE", json.dumps(result, sort_keys=True))
    print("D4B5_GRID_FINAL", SCREEN_STATUS, "clinical_accuracy_pass=false",
          "dynamic_sts_validated=false")
    return 0


if __name__ == "__main__":
    sys.exit(main())
