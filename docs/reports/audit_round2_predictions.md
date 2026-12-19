# Audit round 2: predictions before the runs

**Date:** 2026-12-19
**Prompt:** `docs/prompts/cc-prompt-121-audit-physics.md`, section 1. Written and committed
before any run of section 5, and not edited after. Scored in `docs/reports/audit_round2.md`.

Every "today" value is from the records of the code before this round: the harness rows in
`benchmarks/results.jsonl` (commit `d1d6b39`, prompt 108's validation rows; VAL-022's of
`6fe887b`), and the five product runs of record at 320x120 under `cuda`
(`results/builder108/runs/cuda/`, read by `docs/reports/probe121/state121.py` into
`docs/reports/probe121/records/state_v5.json`). The same script reads this round's runs, so one
instrument scores each prediction. A range is the change I expect from the mechanism named; a
result outside it means the mechanism is not the one at work, or not the only one.

## What changes, in one line each

- **Wall functions (2a).** Below y*_0 the wall cell's held eps falls by the factor y*/y*_0 (to
  the virtual distance), and its production becomes quadratic in the slip. Above y*_0 eps is
  unchanged and the production is the non-equilibrium form, which equals the old one only where
  the slip is the log law's.
- **Deposition (2b).** Walls take u*/I in place of D / 1 mm: 5 to 30 times more at the room's
  median wall u_k (0.034 m/s), most for the large classes. Ceilings and undersides take almost
  nothing from 0.5 um up (gravity opposes); 0.1 um gains on every surface. Floors change by less
  than 1% from 0.3 um up (settling dominates) and rise for 0.1 um.
- **Buoyancy and openings (2c).** Settling 0.12% slower; the floor returns now pass the 5 um
  class's settling flux (0.17% of the supply velocity).
- **Stopping rule (3).** Every steady solve runs at least 9 outer iterations more (the hold),
  reads the ring of air cells the FLUID mask left out, and cannot stop on a capped correction or
  unconverged k and eps solves.

## The predictions

| # | Quantity (today) | Prediction | Mechanism | If it misses |
|---|---|---|---|---|
| P1 | Product L0 flow, 320x120: wall sides below y*_0, 99 of 1,432 (6.9%) | falls to 3 to 7% | k rises where eps was overstated, so y* rises past the floor at some of them | below 3%: k rose more than the eps factor explains; above 7%: the production change lowered k |
| P2 | Same: median k in the wall cells below y*_0, 2.49e-4 m^2/s^2 | rises 1.5 to 4 times | the held eps there falls by y*/y*_0 (up to 5.5 times), production barely changes at low k | below 1.5: the quadratic production fell more than eps; above 4: a feedback through nu_t and the slip |
| P3 | Same: median nu_t in those cells, 4.43e-5 m^2/s | rises 2 to 10 times | nu_t = C_mu k^2 / eps with k up and eps down | as P2 |
| P4 | Same: median k over every wall cell, 3.87e-3; median nu_t over the air, 3.60e-4 | each within 20% | 93% of the wall sides are above the floor, where only the production's form changes | outside: the non-equilibrium production moves the room's turbulence, not only the sublayer's |
| P5 | Product bulk speed at the four sensors (1.444, 0.545, 0.466, 0.951 m/s), median over the air 0.474 m/s | each within 5% | the supply's 0.45 m/s curtain sets the bulk; the changes are at the walls | load-bearing: a miss beyond 5% stops the round before an explanation is written |
| P6 | Product flow, 320x120: stops by error_estimate_and_continuity at 4,389 outer | stops by the rule, 4,400 to 6,500 outer | the hold adds 9; the ring's change and the new wall terms move the slow modes | no stop within 15,000: a stop condition of the prompt |
| P7 | VAL-017 216x72 (m/s over u0): x3 0.0593, x6 0.0368, y2916 0.0797, y0084 0.0579; allowances 0.0703, 0.0933, 0.1356, 0.0522 | x3, x6, y2916 each within 10%; y0084 within 15%, still above its allowance; the row's verdict under the unchanged criterion holds | the Annex 20 room's floor line runs through wall cells below y*_0 more than the others | y0084 below its allowance: the wall fix closed the floor departure; any scored line failing: a stop condition |
| P8 | VAL-017 375x125: did not stop (stalled at 10,000, estimate 0.011 u0) | still does not stop within the cap, or stops with each line within 15% of 216x72's | the stall was a slow mode the wall terms may or may not remove | a stop with lines far from 216x72's: the finer grid now resolves what the coarse one smears |
| P9 | VAL-019 x_r/H 4.85 (measured 6.26), at the cap | 4.4 to 5.3, still at the cap | more turbulence in the near-wall cells under the bubble shortens it; the bubble's wall cells sit below y*_0 | above 5.3: the production change lengthens the bubble, the opposite of the expected |
| P10 | VAL-018 160x60 and 320x120: both stop by the rule (320x120 at 4,389) | both stop by the rule; median nu_t / nu at 320x120 (17.0) within 25% | as P4 and P6 | either at its cap: a stop condition |
| P11 | VAL-020 centreline RMS v/v0 0.0665 (report-only), plate y* median 26 | within 15% | the plate's cells are mostly above the floor | outside: the jet's turbulence is set at the plate more than expected |
| P12 | VAL-001 L2 4.11e-4; VAL-002 40x40 4.55e-3 | each within 1%, pass | laminar: only the hold and the ring's mask move the stop, by iteration error far below the discretization error | outside: the ring's change moved the stop more than a few iterations |
| P13 | VAL-022 Re 100: St 0.1463, C_D 1.487 | St within 0.5%, C_D within 1%, pass | each step now also holds its imbalance to the tolerance: more outer iterations a step, the same answer | outside: the steps were not converged before, and the record was off by that |
| P14 | VAL-024: decay exponent 1.078, widths at 20 and 50 M 1.033 and 0.853 of measured | exponent within 0.01; widths within 5%; pass | grid turbulence away from walls; the wall terms and the hold barely touch it | outside: the side walls' layer reaches the plume |
| P15 | Deposition, share of supply at the last frame, walls (e.g. clean 0.5 um 7.0e-7, seal 0.5 um 2.1e-7) | rises 4 to 30 times, more for larger classes, in every scenario | u*/I against D / 1 mm at u_k 0.01 to 0.1 m/s | below 4 times: the wall cells' u_k is far below the median |
| P16 | Deposition, ceilings and undersides, 0.5 to 5 um (e.g. clean 0.5 um 1.5e-7) | falls by more than 10^3 (to effectively zero) | gravity opposes them (eq. 16b) | any above 10^-3 of today's: the downward form is not applied |
| P17 | Deposition, floors and obstacle tops, 0.3 to 5 um | within 5% | settling dominates; v_s 0.12% slower | outside: the flow near the floor moved |
| P18 | Deposition, 0.1 um, floors and ceilings | rises 1.5 to 6 times | turbulent diffusion through the sublayer at u_k above 0.01 m/s | below 1.5: the wall cells' u_k is low |
| P19 | 0.5 um detection at the configured sensors, at the counter's floor (707 m^-3): none in breach, door, dust and seal; 0 in clean | the same: none in the four, 0 in clean | the sensors are where they were and the bulk flow is within P5 | load-bearing: a sensor that now detects is a change in the product's answer, a stop to report |
| P20 | Room clean time on the 0.5 um channel at its class limit: breach 115.6 s, door 56.0 s, dust 79.0 s, seal 68.7 s | each within 10%, more likely shorter by 0 to 5% | outflow removes over 99.9% of the 0.5 um class; deposition and the flow change move it little | load-bearing: a miss beyond 10% stops the round |
| P21 | Clean-out recovery times per class: 29.6, 32.2, 30.6, 28.3, 27.7 s; room 32.2 s | each within 10% | as P20 | as P20 |
| P22 | 5b: VAL-018's metrics on 160x60, 320x120 and 640x240 | 640x240 stops by the rule within 15,000; its median nu_t / nu within 25% of 320x120's | the grid study the audit asked for (AUD-19); no criterion | a 640x240 that does not stop is reported, not a failure of the row |
| P23 | 5c: one release at CFL 0.4, 0.2 and 0.1 on 320x120: arrival, peak and clean times | the three within one frame interval (1.8 s) of each other at every sensor that detects | the splitting error is small against the frames' resolution | a spread above a frame: the march's step is not converged at 0.4 |

## What each outcome would mean, beyond the line

- P1 to P4 together are the wall fix doing what AUD-03 says: if P2 and P3 hold and P4 does not, the
  room's turbulence was set at its walls more than the audit expected, and the product's bulk
  claims (P5) carry that.
- P15 to P18 are the deposition model doing what AUD-04 says. They change no detection or clean
  time much (P19 to P21) because outflow dominates the product's removal; if they did, the
  product's answers rested on deposition more than the records show.
- A miss on P5, P19, P20 or P21 is load-bearing (the prompt's stop condition): the round stops
  there and reports before any explanation is written.
