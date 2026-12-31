# Predictions for the four held-back states (prompt 126, section 4)

Written 2026-12-30, before any of the four states was solved, and committed alone. Each is the
quick estimate's share for a layout of four sensors: the one chosen over the twelve planned states,
(1.39, 0.71), (2.96, 0.51), (5.69, 0.54) and (7.64, 0.91) m, and the one chosen for normal running,
(2.36, 0.51), (3.16, 0.51), (5.69, 0.54) and (7.64, 0.91) m.

What they are made from: the estimates of the planned states, which hold every single failure below
on its own, and the pilot's estimates of other pairs (`results/orchestrator/robust/results_v3.txt`).
The strategy chat's own predictions were not read.

- **Chosen layout.** In the pilot's pairs its share was close to normal running's plus the change
  each failure makes alone, less one or two points (58.5% for 60.0%, 45.2% for 47.4%, 56.3% for
  57.7%, 42.8% for 46.5%). I add the changes and take 1.5 points off; for the three failures at
  once I take off 3.
- **Layout for normal running.** Where each failure alone costs it, the pair cost about what the
  worse of the two does, not their sum. I take the worse one's share, and the sum where only one of
  them costs.
- **Mechanisms.** With returns 1 and 4 blocked the air of both ends has to cross the floor to the
  middle returns, past the sensors near x 3 and 5.7 m, so both layouts gain on normal running. With
  return 4 blocked and the rack's fan off, no failure helps a sensor much, so this is the lowest of
  the four. With returns 2 and 3 blocked the middle's air leaves at the ends, past the sensors at
  1.39 and 7.64 m; the full batch of the room after two failures has the same two returns blocked
  and gives 59.7% and 43.7%.

| # | State | Layout | Predicted | Range |
| --- | --- | --- | --- | --- |
| P1 | Floor returns 1 and 4 blocked | Chosen over the planned states | 60% | 53 to 67% |
| P2 | Floor returns 1 and 4 blocked | Chosen for normal running | 54% | 45 to 63% |
| P3 | The hood's exhaust off, filters missing over x 1.9 to 3.4 m | Chosen over the planned states | 54% | 48 to 60% |
| P4 | The hood's exhaust off, filters missing over x 1.9 to 3.4 m | Chosen for normal running | 41% | 34 to 48% |
| P5 | Floor return 4 blocked, the rack's fan off | Chosen over the planned states | 43% | 38 to 48% |
| P6 | Floor return 4 blocked, the rack's fan off | Chosen for normal running | 33% | 26 to 40% |
| P7 | Floor returns 2 and 3 blocked, the hood's exhaust off | Chosen over the planned states | 64% | 56 to 72% |
| P8 | Floor returns 2 and 3 blocked, the hood's exhaust off | Chosen for normal running | 43% | 35 to 51% |

In each state the chosen layout has the higher share. All four flows stop by the rule before 15,000
iterations.
