# Experiment 2 - synthetic moving demand · 40 km range · 4 h charge (SCARCITY)

The sharpest test in the project. Scarcity (slow 4-hour charging) is where positioning
matters most, and the moving hotspot gives anticipation something concrete to exploit.
If the learned agent were ever going to beat greedy, it would be here.

## Run it (from the repo root, after the one-time setup in the main README)
```
python run.py stage3 experiment2
```
Loads the 5 saved models, evaluates each on the 4 held-out synthetic days
(2024-03-25 .. 03-28) at eps=0, runs the baselines, and prints a mean +/- std table.
~10-15 min on a laptop CPU. Writes `results_reproduced.csv`.

## Expected result (5 seeds x 4 days)
| policy | served % |
|---|---|
| DDQN (learned) | 57.0 +/- 0.5 |
| random | 55.5 +/- 0.3 |
| greedy-return-nearest | 60.4 +/- 0.5 |
| greedy-return-source | 55.1 +/- 0.4 |

DDQN beats random (+1.5) but **still loses to greedy (-3.4), even though demand moves**.
This is the project's central negative result: the task is throughput-bound, so greedy's
shortest-trip conservation of drone-time and battery beats anticipatory repositioning -
every reposition flight costs more deliveries than the better position buys back. The
stored per-run grid is in `validation.csv`.
