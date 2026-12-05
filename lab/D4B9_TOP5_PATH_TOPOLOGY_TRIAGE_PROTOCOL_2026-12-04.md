# D4B9 — preregistration: classify the path geometry mechanisms of the frozen five dominant knee torque-error muscles

**Registered 2026-12-04 before any D4B9 original-source native run.** Diagnostic classification ONLY. D4B8, GitHub Actions **47145093634**, proved the five indices selected from the original two D4B7 high-flexion poses carry **99.7307%** of absolute muscle-geometry torque error on twelve different knee/hip states, but did not repair the converted model. D4B9 classifies what structural input path features those five contain and whether their route complexity differs from other muscles; it does not assert such features are necessarily causal.

## Fixed inputs and no train/evaluation leakage

Reuse fully verified public 2023 OpenSim model `opensim-org/opensim-models@d9b05d470b1a481c222372c85b75772faf8f7792`, original RajagopalLaiUhlrich2023 source 80 muscles, original public converter `wafisharif/osim2mujoco@8c4d97e96f43c0d1676b8d58b0cff95af72a0f0f` full steps 1+2+3, pinned OpenSim 4.6, MuJoCo 3.15.0. Use a standard free public GitHub Actions runner with read-only permissions. All source/derived model XML and native per-muscle diagnostics are transient; no personal/patient/private Parkour sources/values, tracked snapshots or artifacts.

The **same frozen two asymmetric** highflex reference poses and D4B7 selection rule (a=1, descending sum of absolute `F_native * (r_native-r_source)`, stable original order, five separately for each knee) must reproduce all original D4B4/D4B7 numerical replay gates. The **same twelve bilateral-symmetric** evaluation states (four knee bends [1.95,2.10,2.25,2.40] × three hip flexions [0.85,1.20,1.55] rad) remain selection-held-out. D4B8 primary pooled 12-state per-knee absolute geometry top-five shares must replicate within 0.005 of right 0.99730699, left 0.99730707; original native signed full activation knee error RMS within 0.5Nm of right 122.1134536 and left 122.1132462. No model changes, relabeling, rank tuning or training from twelve states allowed in this experiment.

## New structural / topology measurements

For *each* of the 80 original named muscles, in the **already-public original XML** `MuscleSet`, without exposing its name:
- Count fixed `PathPoint`, moving `MovingPathPoint`, conditional `ConditionalPathPoint` elements and `PathWrap` definitions on each original `GeometryPath`. Check the **source model** has 80 names in *exactly the OpenSim runtime MuscleSet iteration order* (not merely the same names unordered). A failure invalidates all category assignments.
- Determine source wrap presence `>=1 PathWrap` vs source unwrapped `0 PathWrap`, along with number of original geometric path points; do not treat a `PathWrap` declaration as proof that wrapping is ACTIVE at an evaluation pose.
- From the *same* compiled native stage3 MuJoCo model, extract native tendon-route-element count `tendon_num[tendon_id]` for the one-to-one mapped 80 source muscles; require finite, positive route counts. This quantity is a structural proxy only, not physically equivalent to OpenSim wrap count and must not be used as if identical.
- The 2023 source was inspected preliminarily for feasibility before this preregistration: it contains **80** `Millard2012EquilibriumMuscle`, **288** fixed `PathPoint`, **46** declared `PathWrap` across **42** muscles, and **zero** `MovingPathPoint` and `ConditionalPathPoint`. All total counts are frozen as identity checks. **A declared wrap is not an active wrap / proof of fault.**

## Aggregate-only output

For each of the separately selected five-index knee sets and for the other 75 original source muscles, report:
1. count of muscles with >=1 original PathWrap, zero original PathWrap, at least one moving/conditional point, plus sum and min/max original PathWrap and fixed PathPoint counts;
2. min/median/max count of native tendon route elements, summary source-vs-native route complexity proxy without implying one-to-one semantics;
3. knee-right/knee-left frozen top5 overlap count, number of top5 names sharing exact (wrap_count, fixed_point_count) classes, and a 5-entry anonymous geometry-error **share sequence** in descending frozen original training rank. Do NOT report muscle names, original indices, individual force or moment-arm values, addresses, converted XML, provenance-internal model traces or path details;
4. source-wrapped versus source-unwrapped fraction of all 12 held-out absolute geometric error contributions per knee (both all80 and fixed-five). These descriptive fractions are not proof that wrapping causes errors.
5. The original D4B8 pooled top-five share, full activation knee total net error RMS, frozen-five source-reference counterfactual residual RMS, numerical replay and FD/equality/equilibrium gates as controls; do not report new clinical or converter fidelity PASS.

**No prereg "wrapped muscles must dominate" hypothesis is made.** This is a fixed exploratory structural triage. The outcome may be all five wrapped, none wrapped, or a mixture. Only report observed valid distributions. Any mismatched source/runtime muscle names, topology totals, missing native route count, failed D4B8 numeric replay or nonfinite measurements => `TRIAGE_INVALID` and nonzero CI exit. Any successful run status `TRIAGE_VALID_MEASURED` **does not claim a repaired converter**.

## Decision boundary

After valid D4B9, choose an explicit **mechanism-focused** corrective experiment, not an algebraic substitution of original OpenSim moment arms:
- If errors cluster in original declared wraps, inspect wrap object geometry/orientation and whether the native routed tendon goes around the expected cylinder/sphere at high flexion.
- If unwrapped fixed-point path muscles dominate, investigate frame-to-frame path-point coordinates, original coupler dependencies and stage1 conversion/transmission signs.
- If mixed, isolate independently and avoid blanket tuning or fitting against the same 12 evaluation states.

Any actual correction requires a modified converted MuJoCo path/supported converter code with **separate never-used-in-fitting angular states**, original source vs native moment arm and muscle-generated knee torque errors, and explicit activation/contact limits. No loaded STS/hardware safety/clinical GO.
