# Audit round 2: the physics and the stopping rule

**Date:** 2026-12-19 to 2026-12-20
**Prompt:** `docs/prompts/cc-prompt-121-audit-physics.md`
**Branch:** `fix/audit-physics` off `815f171`, unpushed
**Predictions:** `docs/reports/audit_round2_predictions.md`, committed alone at `9419142` before any
run of section 5
**Tables:** `docs/reports/probe121/tables121.md`, generated from the records by
`docs/reports/probe121/tables121.py`. The numbers below are the tables'; a sentence that gives one
points to its table.

The second of three rounds acting on the independent audit (`docs/reports/audit_2026-12.md`):
the wall cells' turbulence terms, the deposition model, buoyancy and settling through openings,
the stopping rule's version 6, and round 1's three carried items. Two of the prompt's stop
conditions came up during section 5; each went to Alex, and what he decided is below.

## What was built

| Commit | What |
|---|---|
| `0020414` | `docs/references/` ignored: the cited papers are licensed copies (Alex) |
| `f25967b` | Rule v6 (a): the velocity step, (e)'s median and the transient step over every live cell |
| `f288770` | Rule v6 (b): an exact fixed point is zero error |
| `a02eb28` | Rule v6 (c): under `error_estimate`, no stop on a capped correction or unconverged k and eps solves |
| `3bff074` | Rule v6 (d): `solver.hold` consecutive iterations (default 10), the count in the checkpoint |
| `e4a34cf` | Rule v6 (e): each transient step held to `mass_imbalance_tol` |
| `864622c` | Rule v6 (f): version 6; earlier versions refused for a march without the override |
| `c5fd5bf` | 2a: the wall cells at the virtual distance (AUD-03) |
| `7215099` | 2c: buoyancy `(rho_p - rho_f)`; settling through the domain's horizontal openings (AUD-30) |
| `856c651` | 2b: Lai and Nazaroff deposition at each wall face's friction velocity; the 1 mm film retired (AUD-04); VAL-010 amended, VAL-025 |
| `5488832` | The one-flip effects keyed to the room they were measured in (the product room's fingerprint moved) |
| `bac89e8` | 0b: the leftover's running absolute sum booked every step, three backends |
| `62c89a7` | 0a: no sensor stand within 1.0 m of the door (`configs/decision/page.yaml`), reference and page |
| `3e3b98f` | 0c: each spot's clean time recorded at each release size |
| `406489a` | Section 4's model elements; cases pointed at the renamed tests; views regenerated |
| `4cbc502` | ADR-011 and ADR-012 notes |
| `4240d11` | The probes: figure 4 digitized, the product state reader |
| `9419142` | The predictions, alone |
| `e57cac1` | Three C++ wall tests moved to the virtual distance |
| `8879dae`, `3c039f6` | VAL-022's `pressure_rtol` 1e-6, then 1e-8 (Alex) |
| `099f393` | The held wall cell's k sink linearised on its own held eps (Alex), three backends |
| `963ca96` | The 80x30 outer counts and the generated views moved to it |
| `a88d47a` | VAL-022's rows at 1e-8 |
| `50c1cd0` | Section 5's records |

The rule's parts share functions, so the commits were split by hunk: a hunk holding two parts sits
in the first part's commit, and only the last commit's tree is tested whole.

### The equations, by source

- **Wall cells (2a).** ANSYS CFX theory guide, section 2.8.1.1, the published statement of the
  scalable form (Grotjans and Menter 1998 was not available; Alex, 2026-12-19): `y~* = max(y*,
  y*_0)`, `y~ = y~* nu / u_k`, held `eps = u_k^3 / (kappa y~)`, production `(tau_w / rho)^2 /
  (kappa u_k y~)` with `tau_w / rho = u_k kappa |U_P - U_wall| / ln(E y~*)`. The wall viscosity is
  unchanged. `src/turbulence.py` `_wall_cell_values`, `core/src/walls.cpp`,
  `core/cuda/src/turbulence.cu`.
- **Deposition (2b).** Lai and Nazaroff (2000): Table 2's closed form of the integral I (valid to
  1% above 0.01 um), eq. 16a (upward), 16b (downward), `u*/I` (vertical), with `r+ = d u* / (2 nu)`
  and `Sc = nu / D`. The friction velocity is `u_k = C_mu^(1/4) k_P^(1/2)` of the air cell beside
  the face, not `sqrt(tau_w / rho)`, so deposition stays finite at stagnation points: our choice,
  resting on the paper's section 3 remark that a fluctuation scale sets the transport through the
  layer. Laminar: `sqrt(nu |U_P - U_wall| / y_P)`. `src/particles.py` `deposition_velocity` and
  `lai_nazaroff_integral`, `src/solver_staggered.wall_friction`, `src/boundary_concentration.py`.
  The extracted text of eq. 16b reads with a sign that makes it negative; Table 2's positive form
  is built (model feedback 6).
- **Buoyancy and openings (2c).** `v_s = (rho_p - rho_f) d^2 g C_c / (18 mu)`; the settling flux
  crosses the domain's top and bottom faces that carry flow (inlets with flow, outlets). Not vents:
  their recirculating pairs balance on the flow alone, and a settling flux through them unbalanced
  the pair (decision 4).
- **The tracer limit (2d).** Particles are tracers: eq. 12's `tau+ = tau_p u*^2 / nu` below about
  0.1 (section 2.2). The 5 um class exceeds it at the product's highest-shear walls (about 0.2 at
  u* 0.2 m/s, AUD-18); Lai (2006) figure 2 shows the original model underpredicting 7 um
  deposition by about ten times. Stated in ADR-011 D and under "Known limits" below.

### VAL-025

Inside the paper's range (u* 0.3 to 3 cm/s, 1.0 g/cm^3) the model against the curves of figure 4,
48 points read from the local copy at 600 dpi: T6, every ratio from 0.959 to 1.084, inside 10%.
Above it, up to the product's 0.2 m/s, the closed form against a numerical integration of eq. 11,
within 10% for every class; **the product range is an extrapolation of the paper's.**

## The stops, and what Alex decided

**VAL-022 failed at its first step.** Rule v6 (e) holds each transient step to
`mass_imbalance_tol`, an absolute per-cell bound of 1e-10 (the corrector's `rho [(u_e - u_w) dy +
(v_n - v_s) dx]`, ECR-001 criterion 6). At `pressure_rtol` 1e-4 the cylinder's first step stalled
at 1.1e-8 (Re 100), 1.6e-9 (Re 40) and 4.0e-9 (Re 60); at 1e-6 it got past them but missed by 8%
at Re 100 (step 1,036) and 16% at Re 60 (step 1,716). Alex chose 1e-8 with the rule unchanged; at
1e-8 every step of the three presets met it (T2). VAL-023 passes at 1e-10, 1e-4 and 1e-6 (orders
2.050 and 0.968 at each).

**The product room on 320x120 stopped stopping.** The flow ran to its 15,000 cap. Isolated one
change at a time (T7, scratch builds of the CPU core, which is the device's bit for bit): rule v5's
stop with the new wall terms ran to the cap too, so did v6 with the FLUID mask, a hold of 1 or no
cap checks, and only the old wall terms stopped it (4,401). The stall was at fluid cell (33, 304)
beside the hood bench's side, not in the BOUNDARY ring. Alex's hypothesis, that y* crossed y*_0 with
the cycle, did not hold: y* stayed between 5.6 and 10.7, below 11.53. The cycle tracked the cell's
own k, swinging by 3.6 times every five or so iterations, with the held eps on its k^2 branch and
production near zero; the k equation's implicit sink read the previous iterate's eps, the held
value of the step before, a step behind k. Linearising the sink on the step's own held eps,
`(eps_wall / k)_old k_new` (Alex), removed the cycle and the room stops at 5,716; halving
`alpha_turbulence` did too (5,721, same cell velocity) and is not a product setting; halving the
pseudo-time step did not. The fix is a discretisation change with the same fixed point (ADR-012's
note). With it VAL-019 and VAL-020, which have run to their caps since their first rows, stop by
the rule too (T2).

## Section 5

Every run from `a88d47a` (VAL-022's from `3c039f6`), cuda on the device alone, Alex having confirmed
it free for the cycle.

- **a. The validation rows** (T2). Every verdict of record holds. VAL-017 216x72's four lines move
  by 4% at most and y0084 stays above its allowance (all four reported, the criterion unchanged);
  375x125 runs to its cap with the scored lines inside their allowances. VAL-022 Re 100's St is
  0.14637 against 0.14634; the onset bracket reads as recorded: Re 60 sheds, Re 40's lift has not
  fallen below 1e-6 within 200 units, the same FAIL by the measure stated as before.
- **b. 640x240** stops by the rule at 9,321, median `nu_t / nu` 16.96 against 16.98 at 320x120 (T2).
- **c. CFL 0.4, 0.2 and 0.1** (T5). No configured sensor detects the dust release at any of the
  three; peak times agree within 0.11 s and the room's clean time within 0.18 s, under a frame of
  0.36 s at CFL 0.4.
- **d. The five scenarios** (T3, T4). Each stops by the rule at 5,716; the bulk speeds move by
  0.15% at most; no configured sensor detects any release at the counter's floor (the clean-out
  at 0 s as before); the room's clean times are 0.5% to 2.6% shorter and the clean-out's recovery
  times 1.3% shorter.

### The predictions, scored

T1 holds the 23. **The four load-bearing ones hold**: the bulk speeds (P5), detection (P19), the
clean times (P20) and the recovery times (P21). The product flow stops by the rule inside the
predicted range (P6), and every validation prediction holds but P9's "still at the cap": VAL-019
now stops by the rule, which the linearised sink did and no prediction foresaw.

The misses, none load-bearing:

- **P2 and P3**: k and nu_t below y*_0 rose 1.26 and 1.61 times, under the 1.5 and 2 predicted. The
  held eps there now goes as k^2, so a smaller rise of k restores the balance; the median eps
  below the floor is 0.99 of before (T3).
- **P15 at 0.1 um**: the walls take 2.4 to 3.6 times the film's share, under 4. The film's
  `D / 1 mm` was largest against `u*/I` for the smallest class, whose Brownian diffusivity is the
  largest. From 0.3 um up the walls take 4.3 to 19 times, rising with size, as predicted.
- **P17**: floors at 0.3 um take 1.37 times in the breach and the dust release, where the
  prediction said within 5%; the floors from 0.5 um up hold. The obstacle term cannot be read as
  tops alone: it books the sides, which take wall deposition, and the door leak's and the seal
  leak's rise 17 to 60 times.
- **P18**: 0.1 um floors rise 1.7 to 7.1 times and ceilings 0.57 to 74 times, wider than the 1.5 to
  6 predicted. The ceilings' spread follows each scenario's flow under the ceiling; I did not
  check the mechanism further.
- **P1** holds at the range's edge with no fall: 99 of 1,432 wall sides below y*_0 before and after.

## Checks

T8 holds the counts.

- **Planted defects.** 35 of 35 Python plants caught by the tests they name (control: 333 passed
  unplanted), 18 of 18 in the CPU core and on the device (control: 19 checks, none failed).
- **The three CUDA counts.** The build under `CFD_CORE_CUDA=ON` and `-Werror` is clean; CTest's
  `cuda` label 166 of 166 and the device's parity modules 1,867 passed, both under
  `CFD_REQUIRE_CUDA=1`. CTest without the device 274 of 274; the CPU parity modules 917 passed.
- **Windows.** 4,087 passed on `099f393`; the five that the sink moved (the 80x30 outer counts and
  the generated components view) fixed in `963ca96` and their two modules rerun green. The suite
  ran with `CFD_DECISION_RECORDS` pointed away: the local product records were made under the base
  file before this round, and the converter refuses them as it should until the batch is rerun.
- **The CI-like pair** under WSL2 (no compiled core and no product records in the test job, as
  CI's): the core job 6,101 passed, the test job 4,143 passed, the CI workflow test among them.
- **The model.** Validates with no error or warning, `views --check` clean, the reconciliation
  green against that JUnit pair with no case naming a test that did not run, ruff clean.
- **Collected tests**: Windows 4,171 before (815f171) and 4,217 after; WSL2 10,268 and 10,338 (T8).

## Decisions I made

1. Rule version 6 for both forms of the rule (with and without (e)), and the hold for
   `error_estimate` only.
2. An exact fixed point is zero error at any fill of the window.
3. The wall friction as two staggered face arrays (`staggered.WallFriction`), handed to the
   concentration boundary; the transport's input port is `ConcentrationBoundary`'s `flowIn`.
4. Settling crosses the domain's openings, not the vents (above).
5. The laminar friction velocity `sqrt(nu |U_P - U_wall| / y_P)`.
6. A clean time between recorded sizes is interpolated in log size; the door rule reads the named
   door segments' leaves and stands only.
7. The core's flow no longer takes a fluid mask; it forms the live one from the cell types.
8. The chained parity test's bound for k, eps and nu_t is twice level one's, and the continuity
   parity case was redesigned at `pressure_rtol` 0.2 so its corrections cap as intended.
9. The one-flip effects stay keyed to the room they were measured in (`MEASURED_ROOM`); the product
   room as it is now has none until prompt 97b's instrument measures it again.
10. The two clean-time datasets stay out of the model's `ReleaseRecord` (model feedback 3); the
    contract test names them as awaiting the model.
11. VAL-016's one-dimensional reference follows the virtual distance, as the code it checks does.

## Decisions escalated

VAL-022's tolerance (Alex: `pressure_rtol` 1e-8, the rule unchanged); the 320x120 stall (Alex: the
isolations, then the hypothesis test, then the linearised sink); the clean-time datasets' place in
the model (model feedback 3).

## Known limits

- **5 um deposition near high-shear walls** is outside the tracer assumption (tau+ above 0.1 at
  u* above about 0.15 m/s); the model underpredicts there, by about ten times at 7 um (Lai 2006,
  figure 2). Recorded in ADR-011 D.
- **The product range of friction velocity** (up to 0.2 m/s) is an extrapolation of figure 4's
  0.3 to 3 cm/s, checked only against the paper's own eq. 11.
- **The configured sensors detect none of the four releases** at the counter's floor, as before.
- **VAL-022 Re 40** stays FAIL by its measure, as recorded before this round.

## After CI: VAL-024's march and the outlet cycle (prompt 121b)

CI on the pull request (run 50647541051, `77e3ff0`) failed one test: VAL-024's march stopped at
its 3 s cap, not by its relative change of 1e-6. The test had passed in the builder's, the
pre-flight's and the tester's CI-like runs, all on the laptop. The difference is the runner's
arithmetic, reproduced under WSL2 with NumPy's AVX-512 loops off, OpenBLAS's Haswell kernel and
four threads (`docs/reports/probe121/cycle121.py`). NumPy 2.4.6, which CI installed under the
`~=2.4.4` pin, gives the laptop's result bit for bit.

T9 holds the runs, one commit at a time on the runner's arithmetic. Main, rule version 6, the
wall terms and the deposition each reach a fixed point (the wall terms leave a cycle of 5e-11);
the held cell's linearised k sink (`099f393`) tips the march into a cycle of about 1e-5 of the
peak on the source row next to the outlet, repeating about every 17 steps, which never reaches
1e-6. It is the UMIST limiter's switching in a fixed step (three Jacobi sweeps every step; upwind
has no cycle), not a physical change, and VAL-024's scores are the same to six figures with it:
the decay exponent and both scored widths pass as before (T2). Recorded as a scheme finding for
Phase 8 in ADR-011 C.

Alex's decision (2026-12-20): the steadiness test reads the scored widths and the decay exponent
at 3 s and at 6 s of one march, to `WINDOW_RTOL` 1e-9, and bounds the cycle's largest step change
after 3 s at `CYCLE_BOUND` 2.5e-5, twice the largest measured; `diffusion_tol` stays the
product's. Built as `march_window` and `window_check` in `validation/line_source.py`; two planted
defects (a plume still spreading by a millionth of a blend, a cycle just above its bound) fail the
new checks, and a harness-row test ties the window's 3 s field to the suite's march bit for bit.
`STEADY_RTOL` and `TIME_CAP` are unchanged, and `march_scalar` (the harness row's march) still
stops by them.

**The product's marches.** None stops on a relative change this cycle could tip:

| March | Its stop | What it reads |
|---|---|---|
| A scenario (`time_integration`) | `t_end`, or a clean-out's hold | every sensor's channel below its absolute threshold for `scenario.hold_time` |
| The release batch (`release_batch.run_spot`) | segment ends 120 s apart to a 600 s cap | the room's highest reading per unit release, times the largest size, below the class limit for the 60 s hold (`held_clean`) |
| The detection, clean and backtracking times (`decision_reference`, `march_records`) | none: read from stored frames | the first or last frame at or above an absolute level |
| The flow (`solve_steady`, rule version 6) | the error estimate and continuity | the flow's own iterate; momentum is QUICK by deferred correction and k and eps upwind in the product's files, so no limiter switches in it |
| VAL-024's harness row (`march_scalar`, machine of record only) | relative change 1e-6, or the 3 s cap | the plume's step change; on the runner's arithmetic it would stop at the cap with the same scores |

The product's transport uses the same UMIST face value and Jacobi solve (`clean_room_default.yaml`:
`diffusion_tol` 1e-8, CFL 0.1), so a cycle of its own is possible there, unmeasured. It could move
a level-crossing time only where a reading lies within the cycle's amplitude of the level, by a
frame (500 steps in the batch); it cannot hold a run open, since no stop reads the change.

## Model feedback

1. **WallFriction** is represented as the staggered pair `(u, v)` of face arrays, finite and
   non-negative, zero off the wall faces. The prompt's item says "per wall face"; the model may want
   the representation stated.
2. **The transport's input port** reading `wallFriction` is `ConcentrationBoundary`'s `flowIn`
   (`03_architecture.sysml`), drawn in `FlowStateView`; the boundary forms the deposition, not the
   solver.
3. **ReleaseRecord is at the renderer's limit.** One more member, even as a single dataset with one
   interface in the view, takes `DecisionView`'s drawing past it, so `clean_sizes` and
   `room_clean_since` (section 0c) are in the file but not the model; `tests/test_release_batch.py`
   names them in `AWAITING_MODEL` and fails once the model holds them. The record or its drawing
   needs splitting.
4. **OBL-T03-2** says the settling mask never marks the domain's top or bottom faces. Since 2c it
   marks those an opening carries flow through. Proposed: "the horizontal faces between two cells
   that are not SOLID, and the domain's top and bottom faces where an opening carries flow; never a
   wall face or a face of an obstacle."
5. **REQ-S01 and OBL-S01-*** state the stop without version 6's hold, gates and live cells; the
   strategy chat may want them in the text.
6. **Lai and Nazaroff eq. 16b** reads in the extracted text with `exp(-...) - 1` in the
   denominator, which makes the downward velocity negative; Table 2's positive form is built.
7. **The held cell's k sink** (`099f393`) is a discretisation change of record in ADR-012; it may
   deserve an obligation under the turbulence requirement so a regression to the lagged form is a
   model-level finding.
8. **`mass_imbalance_tol` is absolute** (per cell, per unit depth), so a case far from the product
   room's flux scale needs its own pressure tolerance to meet it (VAL-022 at 1e-8).

## For the next prompt

The decision page's records predate this round: the release batch has to run again under rule
version 6 before prompt 122 restates the headline on it. The product room's one-flip effect is
unmeasured until prompt 97b's instrument runs on it.
