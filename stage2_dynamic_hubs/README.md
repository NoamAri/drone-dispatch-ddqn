# Stage 2 — Dynamic hubs, real Manhattan demand

The second formulation. Stage 1 showed that with drones chained to their home hub, RL can
only tie greedy — there is no repositioning lever to learn. So here the drones are freed:
after a delivery the agent chooses WHICH hub the drone lands at (any of the 9), turning
every dispatch into a joint (source hub, return hub) decision — 82 actions instead of 10.
The state gains a per-hub demand forecast so the agent can pre-position toward upcoming
demand. Two guardrails keep the fleet sane: a coverage floor (a nearly-empty hub must call
drones home) and a capacity cap per hub.

The question: **with the freedom to reposition, does the learned agent finally beat greedy?**

## The three regimes

Only `config.py` differs between the regime folders — same code, same data, different world:

| folder | floor | range | charge | character |
|---|---|---|---|---|
| `regime1_floor4_20km_1h` | hard floor = 4 | 20 km | 1 h | abundant, distribution guaranteed |
| `regime2_nofloor_20km_1h` | none (soft -30) | 20 km | 1 h | abundant, distribution must be learned |
| `regime3_nofloor_40km_4h` | none (soft -30) | 40 km | 4 h | **scarcity** — the decisive test |

## Results (5 seeds x 4 held-out days, served %)

| regime | DDQN | greedy-nearest | random | verdict |
|---|---|---|---|---|
| 1 — abundant, floor | 79.3 ± 5.5 | 77.6 | 79.7 | beats greedy (+1.7), ties random |
| 2 — abundant, no floor | 81.4 ± 5.1 | 80.1 | 81.9 | beats greedy (+1.3), ties random |
| 3 — scarcity | 67.9 ± 3.7 | 69.6 | 65.3 | **beats random (+2.6), loses to greedy (-1.7)** |

The pattern that defines the project: under abundance every sensible policy ties (the
guardrails pre-solve distribution, so DDQN ≈ random); under scarcity the decision finally
matters — DDQN clearly beats random, but the myopic greedy wins, because the problem is
throughput-bound and shortest trips conserve the scarce resource (drone-time + battery)
better than anticipation does. Details per regime in each folder's README.

## How to run

```bash
# from the repo root, once:
bash setup.sh

# then any regime (~10-15 min each, CPU only):
bash run_stage2.sh regime3          # or regime1 / regime2 / all
```

Each run loads the 5 saved models from the regime's `models/`, evaluates them on the 4
held-out days at eps = 0, runs the baselines, prints the mean ± std table with a Welch
t-test, and writes `results_reproduced.csv` next to the models. The originally recorded
per-run grid ships as `validation.csv` in each regime folder, so reproduced numbers can
be checked line by line.

## What's in `shared/`

| file | role |
|---|---|
| `engine.py` | pure simulation: drones, battery, charging, orders, floor + cap rules |
| `drone_env.py` | Gymnasium wrapper: 49-dim state (incl. demand forecast), 82-action mask |
| `ddqn.py` | Double DQN agent (online + target nets, replay buffer, masked eps-greedy) |
| `baselines.py` | random / greedy-return-source / greedy-return-nearest / all-hold |
| `eval_saved.py` | the reproduction script every `run.sh` calls |
| `train.py` | training loop — reference only, models are already trained |
| `data_prep.py` | builds `demand_forecast.csv` — reference only, output already ships |

`data/` holds the evaluation inputs: `val_orders.csv` (the 4 held-out days, 20% demand
sample), `demand_forecast.csv`, and the zone lookup table.
