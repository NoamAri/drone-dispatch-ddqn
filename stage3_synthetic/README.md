# Stage 3 — Dynamic hubs, synthetic MOVING demand

Stage 2 ended with greedy still on top, but with an excuse available: in the real
Manhattan data the demand hotspot never moves (it sits on Midtown all day), so there is
nothing for anticipation to exploit. This stage removes that excuse. We built a synthetic
version of the same world where the hotspot shifts predictably three times a day:

| time of day | hotspot |
|---|---|
| morning (06-11h) | city center (Midtown) |
| afternoon (12-16h) | east side (Upper East Side / Lenox Hill) |
| evening (17-23h) | north (Upper West Side / Manhattanville) |

Orders are drawn from a Gaussian blob around the active center plus a citywide baseline,
following a realistic daily volume curve (~18,000 orders/day — the project's working
scale). The CSV schema is identical to the real data, so the exact same engine, env, and
agent run unchanged. The hypothesis: **now the forecast-aware DDQN should finally beat
greedy, because it can pre-position drones before each rush.**

## The two experiments

Same code and data — only `config.py` differs:

| folder | range | charge | character |
|---|---|---|---|
| `experiment1_20km_1h` | 20 km | 1 h | abundant |
| `experiment2_40km_4h_scarcity` | 40 km | 4 h | **scarcity** — the sharpest test |

## Results (5 seeds x 4 held-out days, served %)

| experiment | DDQN | greedy-nearest | random | verdict |
|---|---|---|---|---|
| 1 — abundant | 77.5 ± 1.0 | 77.8 | 77.6 | ties both |
| 2 — scarcity | 57.0 ± 0.5 | 60.4 | 55.5 | beats random (+1.5), **loses to greedy (-3.4)** |

The hypothesis is rejected — and that is the project's central finding. Even with a
predictably moving hotspot, the per-order DDQN does not beat greedy: the task is
throughput-bound, and every anticipatory reposition flight costs more drone-time and
battery than the better position buys back. Verified mechanism and full reasoning in
`../results/FULL_STORY.md`.

## How to run

```bash
# from the repo root, once:
bash setup.sh

# then either experiment (~10-15 min each, CPU only):
bash run_stage3.sh experiment2      # or experiment1 / all
```

Each run loads the 5 saved models, evaluates them on the 4 held-out synthetic days
(2024-03-25 .. 03-28) at eps = 0, runs the baselines, and prints the mean ± std table.
The originally recorded grid ships as `validation.csv` in each experiment folder.

`shared/` is byte-identical to stage 2's `shared/` — same algorithm, same environment;
only the config and the data change. That is the experimental design: change the world,
keep the learner fixed. `data/` holds the synthetic held-out days + forecast.
