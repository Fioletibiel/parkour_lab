# D4B6 — frozen knee/hip static muscle torque error attribution study

Frozen before first D4B6 original-source native CI execution, 2026-11-29. A decomposition study **not** a model fix, clinical study, optimal motor sizing or predeclared biomechanical accuracy PASS.

## Problem and prior immutable evidence

The 2023 original-public OpenSim and full stage3 fitted MuJoCo experiment D4B4 (GitHub Actions `46241641894`, 11 source-free tests PASS and 96 source/native joint torque comparison cells) measured at full synthetic uniform muscle activation **129.4938188 Nm right knee** and **130.0104343 Nm left knee** *net source-native torque RMS errors* in two >120° knee states. Core 4-pose full activation knee errors: **22.1649337 Nm right** and **24.3876524 Nm left**. Its original force-only experiment D4B3 found ~1.47–2.45% original Fmax RMS muscle-force error; fitted stage2 muscle path arms in 2023 still exceeded 13mm RMS at some knee/hip muscle-coordinate pairs (D4B5 12-pose map, Actions `46244162880`). This suggests an arm-geometry bottleneck, **but source/native decomposition is not yet demonstrated**.

## Frozen original public inputs and poses

- `opensim-org/opensim-models@d9b05d470b1a481c222372c85b75772faf8f7792`, official `RajagopalLaiUhlrich2023.osim`, verified original blob `d296dff62a1340a895dfe3a9ae8be03895b2e9f1`, 80 original muscles and 75.337kg original model body mass.
- `wafisharif/osim2mujoco@8c4d97e96f43c0d1676b8d58b0cff95af72a0f0f`, full `--steps 1 2 3` stage3 fitted conversion, OpenSim4.6, MuJoCo3.15.0, Python3.12. All files from independently public upstream sources retrieved transiently to standard free public GitHub Actions runner, no private Parkour checkout or patient data, no model XML/MJCF/geometry or individual muscle arrays uploaded or committed.
- Same prereg D4B4 4 core+2 >120° knee source coordinate states, four simultaneous synthetic (nonphysiological) activations a=0,0.25,0.5,1 and bilateral `knee_angle_r,knee_angle_l,hip_flexion_r,hip_flexion_l`. No new states or fitting based on discovered outcomes.

## Algebra and frozen decomposition method

Let F_s,F_m be corresponding original-source OpenSim equilibrated tendon and fitted native MuJoCo actuator tension, r_s,r_m be source-native moment arms **−dL/dq** computed in each engine at h=1e−6 and 10h with source coordinate couplers and native active equality joints. For each pose, joint and activation:

`Δτ = τ_m − τ_s = Σ_i (F_mi − F_si) * r_si + Σ_i F_mi * (r_mi − r_si)`

- **Force-only component:** `Δτ_F = Σ(F_m−F_s) * r_s`.
- **Geometry-only component:** `Δτ_G = ΣF_m * (r_m−r_s)`.
- **Total:** `Δτ_total = Δτ_F + Δτ_G`. Numerically assert an exact per-cell identity vs recomputed native minus source `max_abs_identity_residual_Nm ≤ 1e−8` (floating point allowance), and repeat source-native original D4B4 *net total* knee RMS highflex/core results within **0.25 Nm** (predeclared reproducibility tolerance; > tolerance means invalid measurement).
- Aggregate separately for core and highflex, activation and each knee/hip coordinate: RMS, max absolute, and signed mean of total/force-only/geometry-only terms in Nm and RMS normalized by original 75.337kg in Nm/kg.
- To avoid antagonist cancellation, separately calculate **sum of absolute per-muscle contribution** for force-only `Σ|ΔF_i*r_s_i|`, geometry-only `Σ|F_m_i*Δr_i|` and exact full per-muscle `Σ|F_m_i*r_m_i − F_s_i*r_s_i|`. Report mean and max across poses in Nm.
- Report an informative diagnostic ratio `RMS_geometry/(RMS_geometry+RMS_force)` per joint/activation. This is **NOT** a true variance share or a causal fraction; opposing signed components may cancel. A value >0.5 is indicative of a geometry-dominated *magnitude* only in the selected states. Report sign flips at original |tau|>=5Nm unchanged from D4B4.

## Validity gates

Reuse the full D4B4 original-source stage3 native setup and measurement (complete 80 muscle actuator matching, 4+2×4 activations×4 joints = **96** moment cells, source original QErr/native active equality residual ≤1e−9 for all normal and FD h/10h states, source tendon/fiber equilibrium residual ≤1e−6 original Fmax and no convergence failure, no finite difference instability ≥99% FD consistency at 1e−6 meters). No NaN/Inf bypass or partial-denominator PASS.
- D4B6 must not silently change D4B4 measurement behavior: D4B4 default `summarize_torque` output remains unchanged, and D4B6 obtains original arrays solely inside the ephemeral job using an optional injected **pure numeric summarizer**. The D4B4 verified baseline must be rechecked in the D4B6 same-run stage3 original source, not copied from text.
- Tests must include exact algebraic residual and an artificial case where net force and geometry contributions oppose one another (to catch naive relative shares), a zero-force case and non-finite / shape mutation checks.
- Scientific outcome may be `ATTRIBUTION_VALID_MEASURED` or `ATTRIBUTION_INVALID`. No arbitrary clinical torque/error acceptance threshold, force-velocity/dynamic tissue model or prosthetic safety implication.

**Decision:** if quantified source-native geometry term dominates large high-flexion knee errors across both knees/activations, a separate *causal model-fixing* plan should localize problematic wrap paths, conditional points and two-cylinder tendon routing using original model semantics; change the converter on a fresh research branch only with additional heldout validation and no regression of geometry/force. If forces dominate, revisit stage3 muscle fitting and actuator/tendon behavior instead. **No hardware sizing/loaded sit-to-stand or patient/clinical GO.**
