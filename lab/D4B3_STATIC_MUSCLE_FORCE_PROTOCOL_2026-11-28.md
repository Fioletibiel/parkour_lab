# D4B3-F0 — preregistered static 80-muscle force comparison: original OpenSim 2023 versus fitted MuJoCo

Frozen on 2026-11-28, **before first force computation**. This is a new force *validity and error measurement* study, not a medical efficacy or muscle accuracy PASS. Antecedent P1b source-native CI #45849784493: geometry improved after fitting stage2 in four core poses, but >120° errors remained about 9.44mm path length and 14.87mm arm RMS.

## Original-public-only input and no artifact transfer

- Official open `opensim-org/opensim-models@d9b05d470b1a481c222372c85b75772faf8f7792`, `RajagopalLaiUhlrich2023.osim`, verified original blob `d296dff62a1340a895dfe3a9ae8be03895b2e9f1`, 922865 bytes.
- Public `wafisharif/osim2mujoco@8c4d97e96f43c0d1676b8d58b0cff95af72a0f0f`, **all three conversion stages** `--steps 1 2 3` (no `--speedy`; original 80 muscles; no removed muscles). OpenSim 4.6 / MuJoCo 3.15.0 / Python 3.12.
- Run in standard public Actions using only already-public upstream models; source XML, converted MJCF, geometry, individual muscle values, tracebacks, raw diagnostic logs, scientific source names, and per-pose vectors stay in transient job environment, without upload, cache, source control or echo.
- Same prereg D4B1/D4B2-P1b **4 core** bilateral knee+hip configurations and **2 extra >120°** high-knee 2023 poses. No post hoc pose-selection changes.

## Static equilibrium and muscle-force comparison

- **All 80** original named muscles map one-to-one to MuJoCo muscle tendon and actuator with correct transmission, original Fmax finite and positive; no missing, duplicated, reordered or silently skipped names.
- At each source pose solve enforced OpenSim coordinate couplers, `realizePosition` and assert original QErr <=1e-9; same original coordinates and converter-prescribed dependency/equality solution in native MuJoCo, assert matching active equality-row count and native residual <=1e-9.
- Activate *all* source muscles at the same requested values `0, 0.25, 0.5, 1`. Re-equilibrate OpenSim muscles (`Model.equilibrateMuscles(state)` and `realizeDynamics`) at each pose/activation. Source force = `getTendonForce(state)`; record fiber force projected along tendon and actual held activation; native force = `-mjData.actuator_force[matching muscle actuator]`, qvel=0, using the same actual source-held activation state. Do not equate requests to held activation when the original model applies a minimum.
- Reject NaN/inf native forces and force residuals; do not make a zero sample denominator a PASS.
- Exclude from force-error scoring only original OpenSim samples with failed equilibrium or fiber clamped at minimum with an actual tendon-vs-fiber mismatch >1e-6 × Fmax. Correctly equilibrated slack zero-force samples **stay scored**. Record all 80×4×poses sample count, equilibrium failures, invalid/clamped-excluded samples, and usable fraction.
- For every activation and each cohort, report source/native comparison RMS/mean absolute/maximum force differences as **percent of original individual muscle Fmax**, aggregate over finite usable muscle samples; report passive (0) vs intermediate (.25/.5) vs full active (1) separately, 95th percentile, sample coverage and worst-muscled RMS error **only in aggregated form**. Never release individual source muscle parameter arrays or patient data.

## Validity gates (locked before output)

- Source is pinned and original-source 22 bodies / **22 runtime** OpenSim joints / 39 coordinates / **80** muscles, original source body mass 75.337kg. Original and MuJoCo mappings complete; no unsupported source couplers.
- All source/native constraints at every nominal pose pass QErr / equality residual 1e-9 with nonzero native equality rows.
- Every muscle+activation must have **>=99% usable source equilibrium samples** in its *respective cohort*, after separating clamped non-equilibrium examples; 4 core poses or 2 highflex means practically every muscle and activation requires complete convergence. A failed gate returns `SOURCE_EQUILIBRIUM_COVERAGE_FAIL` and nonzero CI exit, but still publishes aggregate failure counts.
- Native model must compile; 80 actuator muscle state indices unique and nonnegative; all native forces finite at every pose and activation.
- No **absolute muscle-force accuracy PASS** is claimed by this study; valid measured forces have status `FORCE_SCREEN_VALID_MEASURED` with numerical error distribution. Other results `FORCE_SCREEN_INVALID`, with coarse failed stage classification, are not scientific accuracy failures. No dynamic validation.

**GO/NO-GO:** even a valid static force measurement cannot justify assistive torque, Parkinsonism or paresis management, dynamic stand-up/seat-off ability, wearer hardware, clinical or safety claims. Next required independent stage is 2023 high-flexion geometry residual diagnosis and dynamic STS with real seat/foot contacts, alongside a robust passive/tendon and force-velocity limitations analysis.
