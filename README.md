# Parkour Lab — public computational sandbox

This is a public, **source-separated** test environment for computational experiments.
Approved private research records and finished implementations remain in the private `Parkour` repository.
Public GitHub Actions use standard free runners; public workflow logs are visible to everyone.

## Strict publication boundary
- The repository's **tracked files** must contain only authored experiment code, synthetic fixtures, and references to independently public third-party sources. Never commit extracted original anatomical model files, original/converted .osim/.xml/.mjcf, mesh geometry, derived source arrays or participant data.
- An explicitly scoped workflow may temporarily check out an **already publicly published** OpenSim example model and an open-source converter on the public CI runner *only to measure reproducible aggregate results*. These ephemeral sources and converted models are never committed, uploaded as artifacts, cached or pasted into logs.
- Do not check out the private Parkour repo or read any private files, tokens, secrets, credentials, patient data, unpublished clinical datasets or private source-specific transforms into this public job. Restrict permissions to `contents: read`.
- No paid runners. No cloud resource creation. Public logs must contain only aggregate errors/statuses; never detailed anatomical source data.
- A successful public-source OpenSim kinematics result does not establish muscle-force fidelity, dynamic sit-to-stand, assistance feasibility, or clinical safety.
- All research interpretation and transfer of reviewed aggregate observations into the authoritative private project remain separate.

## D4B1: public-source native OpenSim–MuJoCo probe (experimental branch)

`experiment/d4b1-public-open-model-native-20261125` contains `lab/d4b1_open_model_native.py` and its GitHub Actions workflow. Both inputs are retrieved transiently from their **original public** repositories at fixed source commits:

- `opensim-org/opensim-models@d9b05d470b1a481c222372c85b75772faf8f7792`, Rajagopal2016 and RajagopalLaiUhlrich2023. Original published scientific work and citations are identified in `Models/Rajagopal/README.txt` upstream.
- `wafisharif/osim2mujoco@8c4d97e96f43c0d1676b8d58b0cff95af72a0f0f` (converter, upstream Apache-2.0 licensing), Python 3.12, OpenSim 4.6 and MuJoCo 3.15.0.

The probe compares 4 synthetic **coordinate inputs** for both openly published source models and a distinct 2-pose >120° high-flexion extension for the 2023 model. Comparison uses actual OpenSim source and actual MuJoCo native FK; the converter's own joint dependency helper is used, so this is **not a completely independent model conversion algorithm**. It records only counts, max errors and PASS/FAIL in public stdout. No participant data or private original-source assets are involved.

This experimental workflow must be evaluated on its own merits; do not treat successful CI startup or the older synthetic results as native anatomical validation. For detailed governance, refer to the private project documentation (not copied here).

## D4B2-P1a — real public-source 80-muscle path screening

The **2026-11-26** native OpenSim-to-MuJoCo muscle-path baseline ran on the public standard runner as GitHub Actions [45848997334](https://github.com/Fioletibiel/parkour_lab/actions/runs/45848997334), using **only transient, publicly published official Rajagopal source models**. 9/9 source-free preflight tests passed; all 80 named muscles in each model were compared against unoptimized stage-1 MuJoCo tendons. Four core static poses per original model and two 2023-specific >120° poses were included. Source/native finite difference self-consistency, original QErr and native equality residual gates passed.

**Important scientific caution:** the measured stage-1 paths still exhibit substantial **outlier errors**. The 2016 and 2023 core worst absolute muscle-path length errors were approximately **204 mm**, while the worst scored knee/hip arm pair RMS errors were approximately **57.8 mm**. The 2023 beyond-120° pose extension showed ~**9.44 mm** worst path-length error and ~**14.9 mm** worst arm-pair RMS error. Small median muscle errors do **not** make this an accurate anatomical muscle model.

This study's `SCREEN_VALID_MEASURED` outcome refers **only to coverage and soundness of the measurements**. Stage-2 fitted muscle-path accuracy, stage-3 muscle forces, tendon elasticity, dynamic sit-to-stand and clinical safety were **not** validated. See the [frozen D4B2-P1a protocol](lab/D4B2_MUSCLE_PATH_SCREEN_PROTOCOL_2026-11-26.md). Detailed interpretation and follow-up are maintained in the private research repository.

## D4B2-P1b — stage2 fitting measured on original 2023 model

The original-public-source P1b fitted-path comparison **succeeded as a valid native measurement** on GitHub Actions [45849784493](https://github.com/Fioletibiel/parkour_lab/actions/runs/45849784493). The exact same 2023 OpenSim model, 80 muscle paths, four core states and two >120° states were compared against transient converted stage1 and stage2 MuJoCo files from one pinned conversion. Sixteen source-free tests passed.

| Absolute path or knee/hip arm error | Original stage1 | After stage2 fitting |
| --- | ---: | ---: |
| Core worst path length error | 203.96 mm | **8.04 mm** |
| Core overall path length RMS | 20.96 mm | **1.03 mm** |
| Core worst scored arm pair RMS | 57.82 mm | **9.00 mm** |
| >120° worst path length error | 9.44 mm | **9.44 mm** |
| >120° worst scored arm pair RMS | 14.87 mm | **14.87 mm** |

This shows strong improvement in the four core poses but **virtually no improvement in 2023-specific high knee flexion**. `SCREEN_VALID_MEASURED` only certifies a valid experiment and its observed errors; **muscle-path accuracy PASS, muscle forces, tendon dynamics, sit-to-stand and clinical safety are not established**. Protocol: [D4B2-P1b](lab/D4B2_P1B_STAGE2_PROTOCOL_2026-11-26.md).

## D4B3 — original-source fitted muscle force comparison (2026-11-28)

The full three-stage public-source 2023 OpenSim→MuJoCo conversion ran on free standard GitHub Actions [46187833112](https://github.com/Fioletibiel/parkour_lab/actions/runs/46187833112). Ten source-free tests passed; the **80** original muscles were measured at **four** core knee/hip poses plus **two** high-flexion poses and activations **0, .25, .5, 1**. All **1,920** source/native static-muscle-force sample pairs were finite and usable, and there were **zero** failed original muscle equilibrium solves (with valid clamped fiber equilibrium retained). Native solver constraints and source coordinates passed residual checks.

| RMS error as % of each original muscle's maximum isometric force | Core 4 poses | 2023 >120° 2 poses |
| --- | ---: | ---: |
| Passive, a=0 | 1.55% | 1.47% |
| Activation a=0.25 | 2.05% | 1.86% |
| Activation a=0.5 | 2.33% | 2.29% |
| Full, a=1 | 2.29% | 2.45% |

The largest individual force error was **7.24% original Fmax**. These measurements establish **valid static force screening**, NOT a predeclared muscle-force accuracy PASS or physical therapy performance. Since the earlier stage2 muscle-path study still found **~14.87 mm worst knee/hip moment-arm RMS** in high flexion, matching force alone cannot establish matching generated joint torque. The next comparison must directly measure both signed net \(\Sigma F_i r_i\) and absolute contribution errors across knee and hip joints. No dynamic sit-to-stand, neurological impairment model, wearer or clinical safety claim is made. Frozen protocol: [D4B3 static force](lab/D4B3_STATIC_MUSCLE_FORCE_PROTOCOL_2026-11-28.md).

## D4B4 + D4B5 — original 2023 high-flexion joint-torque fidelity problem

Actual public source-native Actions runs [D4B4](https://github.com/Fioletibiel/parkour_lab/actions/runs/46241641894) and [D4B5](https://github.com/Fioletibiel/parkour_lab/actions/runs/46244162880) both completed successfully on 2026-11-29. They were performed on the pinned official public RajagopalLaiUhlrich2023 model, not patient data.

**D4B4:** Full fitted stage3 OpenSim-versus-MuJoCo muscle-derived joint-moment comparison across 80 source muscles, four bilateral knee/hip joints, four core states plus two >120° states and activations 0, .25, .5, 1. Its algebraic geometry/FD and source/native constraint checks passed, but at full *synthetic simultaneous* activation the **RMS signed-net knee-moment errors** were substantial:

| Knee/hip joint, signed net error RMS at a=1 | Four core poses | Two 2023 >120° knee poses |
| --- | ---: | ---: |
| Right knee | 22.16 Nm | **129.49 Nm** |
| Left knee | 24.39 Nm | **130.01 Nm** |
| Right hip | 6.86 Nm | 3.27 Nm |
| Left hip | 7.88 Nm | 3.32 Nm |

This compares **muscle-generated moments only** (summed tendon force×moment arm), not required assistive motor torque or physical sit-to-stand dynamics. **A measurement-valid D4B4 outcome does not mean moment accuracy PASS.** Audit correction: the original CI workflow accidentally selected the previous D4B3 unit-test module despite a D4B4 label; the main workflow selector was fixed at commit `0cdc2884bee804e07cbd08cd139ce1940af85391` and the actual D4B4 eleven regression tests are being reverified. The original source-native numerical outcome remains independently recorded.

**D4B5:** Twelve *new* bilateral knee bends ~111.7–137.5° at three hip angles ~48.7°, 68.8°, 88.8°, comparing all 80 original-source muscle paths before/after stage2 fitting. **Worst fitted absolute path length discrepancy remained ~10.27 mm** and **worst fitted knee/hip arm pair RMS ~13.92 mm** across each hip row, virtually unchanged by stage2 optimization. Do not equate small average errors with reliable highflex knee geometry.

### D4B6–D4B8: verified original-source highflex knee torque error attribution and frozen-five transfer

All three source-native original OpenSim 2023 → fully stage3-fitted native MuJoCo measurements were verified in standard public GitHub Actions and merged into this laboratory main branch. All 80 muscles, source identity, static equilibrium, original knee/hip constraints and h/10h finite difference numerical consistency were checked. No private data or redistributed model files were used.

| Real native experiment | Principal measured result | GitHub Actions |
| --- | --- | --- |
| D4B6: force vs geometry | At >120° knee bend, a=1: source/native signed net knee error RMS ~129.49 Nm R / 130.01 Nm L. **Geometric** contribution RMS ~130.82/130.86 Nm, versus **force-only** contribution RMS ~1.56/1.22 Nm. Original data reproduced; exact algebra identity checked. | [Run 46316138092](https://github.com/Fioletibiel/parkour_lab/actions/runs/46316138092) |
| D4B7: five-muscle ranking on the two original source highflex poses | Selected top-five source muscle contributions cover ~**99.73%** of absolute knee geometry error in both knees. Substituting original source moment arms *only algebraically, in those same poses* reduces net error RMS to ~1.29 Nm R / 1.00 Nm L. | [Run 46362471132](https://github.com/Fioletibiel/parkour_lab/actions/runs/46362471132) |
| D4B8: **12 other positions** with original top five unchanged | For 4 knee bends × 3 hip flexions, the same five selected ONLY on two earlier asymmetric poses still cover **99.7307%** of pooled absolute geometry error in each knee. Native/source net error RMS ~122.11 Nm; source-arm substitution algebraically yields ~1.94 Nm residual (**98.4%** reduction). 35/35 source-free tests passed. | [Run 47145093634](https://github.com/Fioletibiel/parkour_lab/actions/runs/47145093634) |

**Scientific qualification:** D4B8 is held out from *five-muscle ranking selection* but **not certified held out from the upstream converter's stage2/3 fitting data**. Reference arm substitution is a diagnostic counterfactual, **not an implementation of a repaired native MuJoCo muscle path**. The high-flexion joint-torque mismatch remains real and uncorrected; no dynamic loaded sit-to-stand, neurological subject model, orthosis motor sizing or safety claim is established.

**Next study in progress:** [D4B9 original path topology triage draft](https://github.com/Fioletibiel/parkour_lab/pull/10) examines source PathWrap / PathPoint and native tendon-route categories of these same five muscles without exposing names or anatomical arrays in public logs. Distinguish an original declared wrap from an actively engaged wrap and do not infer structural cause from correlation.



**GO/NO-GO:** Original-source kinematic and static-force measurements are successful, but fitted highflex muscle arms and knee moments are **not sufficiently validated to design wearable motor assistance**. Dynamic sit-to-stand, foot/seat contact transitions, balance and clinical safety remain NO-GO.

## Original source-free synthetic engine experiments

The following rules describe the legacy **synthetic-only** jobs, not the separate D4B1 public-source native workflow above. All results require review before use in private research.

## Legacy synthetic experiment boundaries
- Track only wholly synthetic fixtures, source-free mathematical examples and authored reproducible scripts. The separate D4B1 workflow may temporarily read public official OpenSim examples but must never add them to tracked files or artifacts.
- **Never commit** private repository files, original/derived model XML/MJCF, anatomical parameter arrays, patient/participant data, proprietary test sets, unpublished reports, tokens, API keys, or private source-specific transforms.
- Public GitHub Actions **logs and artifacts are public**. Print aggregate synthetic measurements in synthetic workflows and only aggregate error/status measurements in public-source native workflows. Restrict workflows to least-privilege `contents: read`; no secrets or private checkouts.
- Use **standard** `ubuntu-24.04` GitHub-hosted runner. Avoid larger paid runners and persistent caches/artifacts unless deliberately requested.
- Do not regard synthetic PASS as anatomical dynamic validity, human assistance, medical or clinical safety, or original-source knee equivalence.
- All scientific decisions, confidential source checks and integration remain outside this public lab.

## SIM-026C4B2D2 synthetic engine test
`lab/sim026c4b2d2.py` builds a fresh two-body chain and applies one scalar native quartic equality constraint. Its seven frozen angle samples (rad), 500-step idle and 500-step torque-driven paths, and unit/mutation tests are synthetic, **not derived from any original model**.

Run locally:
```sh
python -m pip install --only-binary=:all: 'mujoco==3.3.6'
python -m unittest discover -s tests -v
python -m lab.sim026c4b2d2
```

GitHub Actions executes both; review the run/job logs before exporting a compact verification result. A successful run here is evidence about only a minimal synthetic connected mechanism—not about any real skeleton.

No rights to redistribute third-party anatomical model files or derivatives are implied by this repository. Public-source native processing is ephemeral and outputs only aggregate numeric validation statistics.
