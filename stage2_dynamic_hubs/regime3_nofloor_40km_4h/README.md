# Regime 3 - no floor + empty penalty (-30) · 40 km range · 4 h charge  (SCARCITY)

The key regime. Slow 4-hour charging makes *ready* drones scarce, so the dispatch decision finally
matters. (40 km range ensures battery distance isn't the limiter, isolating scarcity as the cause.)

## Run it (from the repo root, after the one-time setup in the main README)
```
python run.py stage2 regime3
```

## Expected result (5 seeds x 4 days)
| policy | served % |
|---|---|
| DDQN (learned) | 67.9 +/- 3.7 |
| random | 65.3 |
| greedy-return-nearest | 69.6 |
| greedy-return-source | 65.3 |

The relationship **inverts**: DDQN now **clearly beats random (+2.6, significant; seed std only
+/-0.28)** -- the first regime where learning demonstrably beats random. But the myopic
greedy-return-nearest now **beats DDQN (-1.7)**: under scarcity, shortest-trip conservation wins, and
anticipatory repositioning is a net cost. Absolute served falls (~81% -> ~68%) because slow charging
throttles throughput.
