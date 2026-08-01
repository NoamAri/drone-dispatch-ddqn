# Battery-Constrained Drone Dispatch with Double DQN

Master's course project in Reinforcement Learning. We take the Double-DQN taxi-dispatch
method of COX (Liu, Li & Wu 2022, IEEE T-ITS) and transfer it to drone delivery: a
central dispatcher assigns 72 drones (9 hubs) to ~18,000 orders/day across Manhattan,
driven by real NYC demand data. The novelty vs. taxis is a hard battery constraint -
a drone sent beyond its battery is stranded and lost for hours.

All models are pre-trained; every result re-runs with one command.

## Setup (once, ~2 minutes)

```
python -m venv venv

source venv/bin/activate     # macOS / Linux
venv\Scripts\activate        # Windows

pip install -r requirements.txt
```

## Explore

The visual tour (recommended): tabs for the story and each experiment, charts, the
recorded result grids, a live hour-by-hour map of every delivery day, and a
"Run it live" button:
```
streamlit run app.py
```

Or from the terminal:
```
python run.py stage1                # the constraint study           (~5 min)
python run.py stage2 regime3       # real data, scarcity            (~15 min)
python run.py stage3 experiment2   # moving demand, scarcity        (~15 min)
python run.py all                  # everything
```
Runs print progress line by line, end with the mean ± std tables shown below, and write
`results_reproduced.csv` next to the recorded `validation.csv` so you can diff them.

## What the project found

Stage 1 (fixed hubs) asks how a hard constraint should be represented. As a reward
penalty, battery safety is never learned - the agent either accepts strandings (31.5%
served) or freezes (13.0%). Enforced by action-masking, it immediately matches the
strong greedy baseline with zero strandings. Lesson: enforce hard constraints in the
action space, don't price them into the reward.

Stages 2-3 free the drones (the agent picks each landing hub and sees a demand
forecast) and ask whether learning beats a greedy heuristic. It beats random clearly
under scarcity, edges greedy under abundance - but whenever resources are scarce,
myopic greedy wins, even on synthetic data built so the demand hotspot moves
predictably. The verified reason: the task is throughput-bound, and shortest trips
conserve drone-time and battery better than anticipatory repositioning. A robust
negative result; the remedy (fleet-level repositioning on a slower clock, closer to
what COX's taxis could do) is future work.

Served % (5 seeds x 4 held-out days):

| setting | DDQN | greedy | random |
|---|---|---|---|
| stage 2 - abundant, hard floor | 79.3 ± 5.5 | 77.6 | 79.7 |
| stage 2 - abundant, no floor | 81.4 ± 5.1 | 80.1 | 81.9 |
| stage 2 - scarcity | 67.9 ± 3.7 | **69.6** | 65.3 |
| stage 3 - moving demand, abundant | 77.5 ± 1.0 | 77.8 | 77.6 |
| stage 3 - moving demand, scarcity | 57.0 ± 0.5 | **60.4** | 55.5 |

The spread is the standard deviation over all 20 seed-day pairs, so it reflects
day-to-day demand variation more than run-to-run noise. Across seeds the agent is much
tighter: 0.4, 1.5, 0.2, 0.8 and 0.4 points for the five rows above, in order.

Stage 1 shipped model: DDQN 62.4 vs greedy 63.0, zero strandings (earlier 1 h-charge
iteration: 69.7 vs 69.9; logs in `results/stage1_iteration_logs/`).

## Folder map

```
app.py                   the visual tour
run.py                   one command per result
stage1_fixed_base/       the constraint study
stage2_dynamic_hubs/     free drones, real data (3 regime folders)
stage3_synthetic/        free drones, moving demand (2 experiments)
results/                 FULL_STORY.md, SUMMARY.csv, figures/
presentation/            slide deck + abstract
```

You never need to open the stage folders to run anything. If you do, the pattern is
always the same: `shared/` holds the code (engine, Gym env, DDQN agent, baselines,
evaluation script), each scenario folder holds a `config.py` (the only thing that
differs between scenarios), 5 trained models, and its recorded `validation.csv`.

## Notes

- DDQN evaluation is deterministic (eps = 0), so numbers reproduce to the decimal;
  the random baseline uses fixed seeds.
- Training code ships for reference (`train.py`) but never needs to run. The raw NYC
  parquet (~50 MB) is not shipped; the processed evaluation CSVs are, and `data_prep.py`
  documents the pipeline.

References: Liu, Li & Wu (2022), IEEE T-ITS · van Hasselt et al. (2016), Double DQN ·
Mnih et al. (2015), DQN.
