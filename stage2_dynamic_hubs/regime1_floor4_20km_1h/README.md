# Regime 1 - hard coverage floor = 4 · 20 km range · 1 h charge

The first validated movable regime. A hard rule keeps every hub stocked (a hub with <=4 idle drones
must send drones home), so fleet distribution is *guaranteed* by the environment.

## Run it (from the repo root, after the one-time setup in the main README)
```
python run.py stage2 regime1
```
Loads the 5 saved models, evaluates each on the 4 held-out days (Jan 26/29/30/31) at eps=0, runs the
baselines, and prints a mean +/- std table. ~10-15 min on a laptop CPU. Writes `results_reproduced.csv`.

## Expected result (5 seeds x 4 days)
| policy | served % |
|---|---|
| DDQN (learned) | 79.3 +/- 5.5 |
| random | 79.7 |
| greedy-return-nearest | 77.6 |
| greedy-return-source | 73.2 |

DDQN **beats greedy (+1.7)**, **ties random (-0.4)**. Seed std +/-0.47 (very reproducible).
Interpretation: the hard floor makes good distribution free, so even random does well; learning beats
greedy but cannot separate from random.
