"""
eval_saved.py - load the 5 saved DDQN models for ONE experiment and reproduce its results.

No training. Evaluates each seed model on the held-out days at eps=0, plus the baselines
(greedy-return-nearest, greedy-return-source, random x5 seeds), and prints a mean +/- std
table and a Welch t significance test. The experiment is selected entirely by which folder's
config.py is on the path (run.py sets that up), so this one script serves every
regime/experiment folder in stages 2 and 3.

Run it via `python run.py` at the repo root, or directly from an experiment folder:
    PYTHONPATH=".:../shared" python ../shared/eval_saved.py

Options (used by the visual app for a fast preview; defaults reproduce the full grid):
    --seeds 0            evaluate only these seed models
    --days 1             use only the first N held-out days
    --random-seeds 0     random-baseline seeds to run
"""
import argparse
import csv
import math
import numpy as np
import pandas as pd

import config as C                                  # the regime's config.py (paths + battery/charge/floor)
from drone_env import DroneDeliveryEnv
from ddqn import DoubleDQNAgent
from baselines import GreedyReturnSource, GreedyReturnNearest, Random

PEAK = range(17, 21)


def load_days():
    df = pd.read_csv(C.VAL_CSV)
    return [(d, df[df.day == d].reset_index(drop=True)) for d in sorted(df.day.unique())]


def eval_policy(day_df, policy):
    env = DroneDeliveryEnv(day_df)
    env.reset()
    done = False
    info = {}
    while not done:
        _, _, term, trunc, info = env.step(policy(env))
        done = term or trunc
    eng = env.engine
    st = eng.o_status
    hour = (eng.arrival * C.SLOT_MIN) // 60
    peak = np.isin(hour, list(PEAK))
    info["peak_served_pct"] = round(100 * np.mean(st[peak] == 2), 1) if peak.any() else 0.0
    return info


def make_ddqn(agent):
    return lambda env: agent.act(env._state(), env.action_mask(), eps=0.0)


def welch_t(a, b):
    a, b = np.array(a, float), np.array(b, float)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    return (a.mean() - b.mean()) / math.sqrt(a.var(ddof=1)/len(a) + b.var(ddof=1)/len(b) + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--days", type=int, default=None, help="use only the first N held-out days")
    ap.add_argument("--random-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    SEEDS = args.seeds
    RANDOM_SEEDS = args.random_seeds

    charge_h = 100.0 / C.CHARGE_RATE_PCT_PER_SLOT * C.SLOT_MIN / 60.0
    print("=" * 70)
    print(f"REGIME: floor={C.COVERAGE_FLOOR}  empty_penalty={C.EMPTY_HUB_PENALTY}  "
          f"range={C.BATTERY_RANGE_KM:.0f}km  charge={charge_h:.1f}h  cap={C.HUB_CAPACITY}")
    days = load_days()
    if args.days:
        days = days[:args.days]
    print(f"Eval: {len(SEEDS)} saved seeds x {len(days)} held-out days (eps=0), "
          f"{C.N_DRONES} drones, 20% demand.")
    print("=" * 70)
    state_dim = DroneDeliveryEnv(days[0][1]).obs_dim
    rows = []
    ddqn_vals, gnear, gsrc, rnd = [], [], [], []
    ddqn_by_day = {d: [] for d, _ in days}

    total_runs = len(SEEDS) * len(days) + 2 * len(days) + len(RANDOM_SEEDS) * len(days)
    done_runs = 0

    def tick(label, m):
        nonlocal done_runs
        done_runs += 1
        print(f"  [{done_runs:2d}/{total_runs}] {label:38s} served {m['served_pct']:5.1f}%", flush=True)

    for sd in SEEDS:
        p = C.MODELS / f"ddqn_seed{sd}.pth"
        if not p.exists():
            print(f"  !! missing {p}")
            continue
        ag = DoubleDQNAgent(state_dim, C.N_ACTIONS)
        ag.load(p)
        for dname, ddf in days:
            m = eval_policy(ddf, make_ddqn(ag))
            tick(f"DDQN seed {sd} on {dname}", m)
            ddqn_vals.append(m["served_pct"])
            ddqn_by_day[dname].append(m["served_pct"])
            rows.append(["DDQN", sd, dname, m["served_pct"], m["peak_served_pct"], m["stranded"], m["revenue"]])

    for dname, ddf in days:
        for name, cls, store in [("greedy-return-nearest", GreedyReturnNearest, gnear),
                                 ("greedy-return-source", GreedyReturnSource, gsrc)]:
            m = eval_policy(ddf, cls())
            tick(f"{name} on {dname}", m)
            store.append(m["served_pct"])
            rows.append([name, "", dname, m["served_pct"], m["peak_served_pct"], m["stranded"], m["revenue"]])

    for sd in RANDOM_SEEDS:
        for dname, ddf in days:
            m = eval_policy(ddf, Random(seed=sd))
            tick(f"random seed {sd} on {dname}", m)
            rnd.append(m["served_pct"])
            rows.append(["random", sd, dname, m["served_pct"], m["peak_served_pct"], m["stranded"], m["revenue"]])

    def ms(v):
        return (float(np.mean(v)), float(np.std(v))) if v else (0.0, 0.0)

    print("\nserved %  (mean +/- std)")
    for k, v in [("DDQN (learned)", ddqn_vals), ("random", rnd),
                 ("greedy-return-nearest", gnear), ("greedy-return-source", gsrc)]:
        m, s = ms(v)
        print(f"  {k:24s} {m:5.1f} +/- {s:.1f}   (n={len(v)})")

    print("\nper-day DDQN mean served %")
    for dname, _ in days:
        v = ddqn_by_day[dname]
        if v:
            print(f"  {dname}: {np.mean(v):.1f} +/- {np.std(v):.1f}")

    dm = np.mean(ddqn_vals)
    print("\nhead-to-head (DDQN minus baseline)")
    print(f"  DDQN - random                : {dm - np.mean(rnd):+.1f}")
    print(f"  DDQN - greedy-return-nearest : {dm - np.mean(gnear):+.1f}")

    tg, tr = welch_t(ddqn_vals, gnear), welch_t(ddqn_vals, rnd)
    print("\nsignificance (Welch t; |t|>2 ~ p<0.05)")
    print(f"  DDQN vs greedy-nearest: t={tg:+.2f}  -> {'SIGNIFICANT' if abs(tg) > 2 else 'not significant'}")
    print(f"  DDQN vs random:         t={tr:+.2f}  -> {'SIGNIFICANT' if abs(tr) > 2 else 'not significant'}")

    out = C.MODELS.parent / "results_reproduced.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["policy", "seed", "day", "served_pct", "peak_served_pct", "stranded", "revenue"])
        w.writerows(rows)
    print(f"\nsaved per-run numbers -> {out}")


if __name__ == "__main__":
    main()
