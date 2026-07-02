# Battery-Constrained Drone Dispatch with Double DQN

**A transfer study from city-scale taxi dispatching — Master's course project in
Reinforcement Learning.**

We take the Double-DQN dispatching method of **COX** (Liu, Li & Wu, 2022, IEEE T-ITS),
which dispatches taxis at city scale, and transfer it to a structurally similar but
physically different problem: dispatching a fleet of battery-limited delivery drones
across Manhattan under real NYC demand. A central dispatcher decides, for each incoming
order, which warehouse launches a drone (and, later, where the drone lands) — under a
hard energy constraint taxis don't have: a drone sent on a trip beyond its battery is
stranded and lost for hours.

The project asks two questions, in sequence:

1. **How should a hard physical constraint be represented for a value-based learner?**
   (Stage 1) — Answer: enforced in the action space, not encoded as a reward penalty.
   As a soft penalty it is never learned (the agent either accepts strandings or freezes);
   with action-masking the agent immediately learns a safe policy matching strong greedy.
2. **Given the freedom to reposition, can the learned dispatcher beat a greedy
   heuristic?** (Stages 2-3) — Answer: **no, and the why is the finding.** The task is
   throughput-bound; greedy's shortest-trip rule conserves the scarce resources
   (drone-time, battery) that anticipation spends. This holds even on synthetic data
   built specifically so the demand hotspot moves predictably — a robust, mechanistically
   verified negative result.

## Quick start (no training needed — trained models ship with the repo)

```bash
bash setup.sh                    # once: venv + dependencies (Python 3.10+, CPU is fine)

bash run_stage1.sh               # fixed base: DDQN vs baselines on the test day  (~2 min)
bash run_stage2.sh regime3       # dynamic hubs, real data, scarcity regime      (~15 min)
bash run_stage3.sh experiment2   # dynamic hubs, moving synthetic demand         (~15 min)
```

Every run evaluates the shipped trained models on held-out test days and prints the same
tables reported below. `run_stage2.sh all` / `run_stage3.sh all` reproduce everything.

## The three stages

| | folder | world | data | outcome |
|---|---|---|---|---|
| 1 | `stage1_fixed_base/` | drones return to their own hub | real Manhattan (20% sample) | masked DDQN ties strong greedy with zero strandings (69.7 vs 69.9 at 1 h charge; shipped 2 h-charge model: 62.4 vs 63.0); soft penalty fails (31.5% / 13.0%) |
| 2 | `stage2_dynamic_hubs/` | drones choose their landing hub (82 actions, demand forecast in state) | real Manhattan | abundant: DDQN edges greedy (+1.3..+1.7) but ties random; **scarcity: beats random (+2.6), loses to greedy (-1.7)** |
| 3 | `stage3_synthetic/` | same as stage 2 | synthetic, hotspot moves through the day | abundant: three-way tie; **scarcity: beats random (+1.5), still loses to greedy (-3.4)** |

Stages 2-3 report mean ± std over 5 seeds x 4 held-out days, with Welch t-tests. Each
regime/experiment folder contains its trained models, its config, the originally recorded
`validation.csv` grid, and a one-command `run.sh`.

## Headline results (served % = orders delivered in time)

| setting | DDQN | greedy-nearest | random |
|---|---|---|---|
| stage 2, abundant (floor=4, 20 km, 1 h) | **79.3 ± 5.5** | 77.6 | 79.7 |
| stage 2, abundant (no floor, 20 km, 1 h) | **81.4 ± 5.1** | 80.1 | 81.9 |
| stage 2, scarcity (40 km, 4 h charge) | 67.9 ± 3.7 | **69.6** | 65.3 |
| stage 3, abundant (moving demand) | 77.5 ± 1.0 | 77.8 | 77.6 |
| stage 3, scarcity (moving demand) | 57.0 ± 0.5 | **60.4** | 55.5 |

The full grids, figures, and the complete narrative (including the verified mechanism for
*why* greedy wins) are in `results/`.

## Repository map

```
submission/
├── README.md                  <- you are here
├── setup.sh                   one-time environment setup
├── run_stage{1,2,3}.sh        one command per stage
├── requirements.txt           pinned versions the models were trained/evaluated with
│
├── stage1_fixed_base/         code + model + test day for the constraint study
├── stage2_dynamic_hubs/       shared code + data + 3 regime folders (models inside)
├── stage3_synthetic/          shared code + synthetic data + 2 experiment folders
│
├── results/                   SUMMARY.csv, FULL_STORY.md (the complete narrative), figures/
└── presentation/              final slide deck + project abstract
```

Each stage folder has its own README explaining the formulation, the files, and the
expected numbers; each regime/experiment folder has a short README with its exact
expected table.

## Notes on reproducibility

- DDQN evaluation is deterministic (eps = 0 in stages 2-3), so those numbers reproduce
  to the decimal; random-policy numbers use fixed seeds.
- The shipped `validation.csv` files are the original recorded grids — reproduced runs
  can be diffed against them line by line (`results_reproduced.csv`).
- Raw NYC TLC parquet data (~50 MB) is not shipped; the processed evaluation CSVs are.
  `data_prep.py` scripts document (and can regenerate) the full pipeline.
- Stage 1's four-iteration study: the shipped model is the final (2 h charge) training;
  the earlier iterations' evaluation logs ship in `results/stage1_iteration_logs/`.
- Training code ships for reference (`train.py` in each stage), but nothing needs
  retraining: every reported model is included (~100 KB each).
- `requirements.txt` pins the exact versions used (needs Python 3.10-3.12). On a newer
  Python, installing the current latest `torch numpy pandas gymnasium pyarrow` works
  too — evaluation is deterministic argmax, so the numbers are unaffected.

## Source paper

Liu, Z., Li, J., & Wu, K. (2022). *Context-Aware Taxi Dispatching at City-Scale Using
Deep Reinforcement Learning.* IEEE Transactions on Intelligent Transportation Systems.
(Double DQN: van Hasselt, Guez & Silver, 2016. DQN: Mnih et al., 2015.)
