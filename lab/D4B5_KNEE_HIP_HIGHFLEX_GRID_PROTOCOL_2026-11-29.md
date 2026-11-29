# D4B5 — frozen high-flexion static muscle-path stress grid (2026-11-29)

**Registered before first D4B5 original-source CI run.** Separate from D4B4 static joint-moment experiment; do not make D4B4 depend on these new measurements.

## Problem and hypothesis

A real original-source 2023 OpenSim→MuJoCo P1b stage-2 conversion (CI **45849784493**) showed a large improvement in standard poses, but the worst muscle length error (~9.441mm) and knee/hip moment arm RMS (~14.871mm) in two poses with >120° knee bend remained essentially unchanged. It is not clear whether this is an isolated wrapping event, a broadly elevated residual across high knee angles, or dependent on hip flexion. This test maps that uncertainty without changing the prior six pose P1b evidence.

## New predeclared exploration grid

**Same official public original RajagopalLaiUhlrich2023**, pinned source `opensim-org/opensim-models@d9b05d470b1a481c222372c85b75772faf8f7792`, official Git blob `d296dff62a1340a895dfe3a9ae8be03895b2e9f1`, native OpenSim 4.6 and MuJoCo 3.15.0. Same pinned publicly available converter `wafisharif/osim2mujoco@8c4d97e96f43c0d1676b8d58b0cff95af72a0f0f`, **steps 1+2 only**; models/transient converted assets never committed or uploaded. No private Parkour/patient inputs.

Study **12 *new* bilateral-symmetric knee/hip static coordinate states** from a fixed 3×4 grid:

- Knee R and knee L = `[1.95, 2.10, 2.25, 2.40]` radians (about 111.7°, 120.3°, 128.9°, 137.5°).
- Hip flexion R and L = `[0.85, 1.20, 1.55]` radians (about 48.7°, 68.8°, 88.8°).
- For each hip row, compare the four knee values as one full cohort; keep hip rows separate in all public aggregates. All states are inside the original source's nominal clamped ranges: knee 0..2.44346 rad, hip −0.5236..2.0944 rad, including finite-difference perturbations.
- All other coordinates at original source defaults and enforced original coordinate couplers solved; native dependent equality joints solved. No optimization based on these 12 grid labels, no random resampling and no retraining.
- The previous two **original highflex 2023 poses** are not redefined; they serve as a frozen same-run baseline replication check: stage1 worst path-length error must be within **0.01 mm** of **9.44103028 mm**, stage2 worst within **0.01 mm** of **9.44102371 mm**.

## Measurement protocol and validity

Reuse exactly the P1b `lab/d4b2_muscle_path_screen.py` original source/native validation for **all 80 muscle lengths** and **four independent left/right knee+hip coordinate path-length derivative moment arms** by symmetric finite differences `−dL/dq` at h=1e−6 and 10h. No OpenSim `computeMomentArm` on wrapped source paths. Reuse P1b validation of complete names, source QErr/native equality residual ≤1e−9 for all original and perturbed states, full 80 muscle coverage, stable nonzero native equality rows, all values finite, ≥99% FD h vs 10h consistency. If any row invalid, CI exits nonzero and reports only coarse failure stage, not flattering aggregate data.

For each original hip row report stage1 and stage2:
- worst abs muscle length discrepancy [mm], overall length RMS [mm], 95th percentile per-muscle length RMS, and worst muscle-specific length RMS;
- scored original muscle-coordinate arm pairs with peak ≥1mm, average and worst RMS arm error [mm], count RMS≤2mm / source-peak-relative≤5%;
- signed delta stage2−stage1 for these outcomes, including worsening;
- validation coverage and FD consistency; stage1/stage2 absolute muscle path accuracy status remains **NOT_ESTABLISHED**.

No private anatomical data, personal source derivatives, individually named muscle errors, XML/MJCF, meshes or per-state arrays enter public history/logs/artifacts/caches. Each public run uses ephemeral open upstream models only.

**Interpretation caution:** This symmetric static 12-pose exploration is not an independent training/calibration sample, not personalized neurological biomechanics, not an actual chair seat-off, not foot/seat contact, not source-native force torque equivalence and not a clinical/orthosis GO. D4B4 signed torque and later dynamic STS are independent required steps.
