# Experiment 1 - synthetic moving demand · 20 km range · 1 h charge (abundant)

Same abundant regime as stage 2, but the demand hotspot now MOVES through the day
(Midtown -> East Side -> North). If anticipation is worth anything, this is where the
learned agent should shine: it sees the per-hub demand forecast and can pre-position
drones before each rush.

## Run it (from the repo root, after the one-time setup in the main README)
```
python run.py stage3 experiment1
```
Loads the 5 saved models, evaluates each on the 4 held-out synthetic days
(2024-03-25 .. 03-28) at eps=0, runs the baselines, and prints a mean +/- std table.
~10-15 min on a laptop CPU. Writes `results_reproduced.csv`.

## Expected result (5 seeds x 4 days)
| policy | served % |
|---|---|
| DDQN (learned) | 77.5 +/- 1.0 |
| random | 77.6 +/- 0.6 |
| greedy-return-nearest | 77.8 +/- 0.7 |
| greedy-return-source | 62.9 +/- 0.5 |

**DDQN ties both greedy and random** (-0.4 / -0.2). Even with a predictably moving
hotspot, anticipation buys nothing under abundant resources: the feasibility rules
already spread the fleet well enough that any sensible policy hits the same
throughput ceiling. The stored per-run grid is in `validation.csv`.
