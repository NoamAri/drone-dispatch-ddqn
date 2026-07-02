# Regime 2 - no hard floor + soft empty-hub penalty (-30) · 20 km range · 1 h charge

Replaces the hard floor with a soft one: hubs *may* empty, but each empty hub costs -30/slot, so good
distribution must be *learned* rather than guaranteed.

## Run it (from the repo root, after the one-time setup in the main README)
```
python run.py stage2 regime2
```

## Expected result (5 seeds x 4 days)
| policy | served % |
|---|---|
| DDQN (learned) | 81.4 +/- 5.1 |
| random | 81.9 |
| greedy-return-nearest | 80.1 |
| greedy-return-source | 73.2 |

DDQN **beats greedy (+1.3)**, **ties random (-0.6)**. Removing the hard floor lifted everyone ~2 pts
but did NOT let DDQN separate from random; it only tripled seed variance (+/-0.47 -> +/-1.46).
