# Stage 1 — Stationary hubs (fixed base)

The first formulation, and the setting of the project's soft-vs-hard-constraint study.
Each drone must return to its OWN home hub after every delivery, so the fleet's spatial
distribution never changes. The dispatcher's only decision, per incoming order, is which
of the 9 hubs launches a drone — or wait (10 actions).

The novel element vs. the source paper (COX taxi dispatch) is the **hard battery
constraint**: a dispatch whose round trip exceeds the drone's remaining battery strands
it — the drone is lost for hours. The study asks how that constraint should be
represented for a value-based learner:

- **Iterations #1-#3 (soft penalty):** stranding is merely penalised. The agent does NOT
  learn safety — a moderate penalty (-50) yields a battery-blind policy that rationally
  accepts strandings (31.5% served, 355 strandings); a harsh one (-200) makes it timid
  (13.0% served). Tuning the penalty only trades stranding for timidity.
- **Iteration #4 (action-masking):** infeasible dispatches are removed from the action
  set. The agent immediately learns a safe policy that **matches the strong battery-aware
  greedy (69.7% vs 69.9%, 1 h charge) with zero strandings**.
- **Iteration #5 (the shipped model):** the same masked setup re-trained under a more
  realistic 2-hour charge. Result: **DDQN 62.4% vs greedy 63.0%, zero strandings** —
  the same finding in a harder world (slower charging lowers everyone's ceiling).

The takeaway: a hard physical constraint should be **enforced in the action space, not
encoded as a reward penalty**.

The per-iteration evaluation logs live in `../results/stage1_iteration_logs/`. The
shipped model and config are iteration #5, so that is the run `evaluate.py` reproduces.

## Run it (after `bash ../setup.sh` once)

```bash
# from the repo root:
bash run_stage1.sh
# or directly:
cd stage1_fixed_base && python evaluate.py
```

Evaluates the saved model (`models/ddqn_best.pth`) and all four baselines on the held-out
test day (30 Jan 2024, 18,400 orders) and prints the head-to-head table plus a verdict.
A couple of minutes on a laptop CPU; writes `results/eval_results.csv`.

Expected table (iteration #5 world, 2 h charge):

| policy | served % | stranded |
|---|---|---|
| greedy-battery-aware | 63.0 | 0 |
| **DDQN (masked)** | **62.4** | **0** |
| greedy-strict | 50.4 | 216 |
| greedy-aggressive | 23.5 | 425 |
| random | 10.1 | 603 |

## Files

| file | role |
|---|---|
| `config.py` | every knob: world constants, rewards, DDQN hyperparameters, paths |
| `engine.py` | pure simulation: slots, drones, battery, charging, stranding, expiry |
| `drone_env.py` | Gymnasium wrapper: 40-dim state, 10 actions, battery-feasibility mask |
| `ddqn.py` | Double DQN agent (online + target nets, replay buffer, masked eps-greedy) |
| `baselines.py` | random, greedy-strict, greedy-aggressive, greedy-battery-aware, all-hold |
| `evaluate.py` | the head-to-head comparison this stage exists to produce |
| `train.py` | training loop — reference only, the trained model already ships |
| `data_prep.py` | raw TLC parquet -> order CSVs — reference only, test CSV already ships |
| `diagnostics_ceiling.py` | shows ~70% is a capacity ceiling, not a policy failure |

`models/` holds the trained networks (`ddqn_best.pth` is evaluated by default);
`data/` holds the held-out test day and the zone/warehouse lookup tables.

## Why the story continues in stage 2

`diagnostics_ceiling.py` shows the ~30% of unserved orders arrive during the evening peak
when zero drones are free — a capacity wall no fixed-base policy can climb (12/hub -> ~94%,
20/hub -> ~100%, for ANY policy). With no repositioning lever there is nothing left for RL
to exploit, which motivated freeing the drones: stage 2.
