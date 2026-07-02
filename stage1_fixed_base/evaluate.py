"""
evaluate.py - final scoring.

Runs every policy (random, the greedy variants, and the trained DDQN) on the SAME held-out
test day and prints a head-to-head comparison. Answers: does the learned dispatcher beat greedy?

Run:
    python evaluate.py                        # uses models/ddqn_best.pth
    python evaluate.py --model models/ddqn.pth
"""
import argparse
import csv

import numpy as np
import pandas as pd
import torch

import config as C
from drone_env import DroneDeliveryEnv
from baselines import (Random, GreedyStrict, GreedyAggressive,
                       GreedyBatteryAware, run_policy)
from ddqn import DoubleDQNAgent


def make_ddqn_policy(agent):
    """Wrap the trained agent as a policy(env) -> action, greedy-ish at EVAL_EPS."""
    def policy(env):
        return agent.act(env._state(), env.action_mask(), eps=C.EVAL_EPS)
    return policy


def evaluate_on_day(day_df, policies):
    """Run each policy on one day's orders; return {name: metrics}."""
    out = {}
    for i, (name, pol) in enumerate(policies.items(), 1):
        print(f"  [{i}/{len(policies)}] running {name} ...", flush=True)
        env = DroneDeliveryEnv(day_df)          # fresh env, identical order stream
        out[name] = run_policy(env, pol)
    return out


def main():
    ap = argparse.ArgumentParser()
    # default to the BEST checkpoint (highest eval served%); fall back to the final model
    default_model = C.MODELS / "ddqn_best.pth"
    if not default_model.exists():
        default_model = C.MODELS / "ddqn.pth"
    ap.add_argument("--model", default=str(default_model))
    args = ap.parse_args()

    np.random.seed(C.SEED)
    torch.manual_seed(C.SEED)

    test = pd.read_csv(C.TEST_CSV)
    test_day = test[test.day == test.day.iloc[0]].reset_index(drop=True)

    # load trained agent
    probe = DroneDeliveryEnv(test_day)
    agent = DoubleDQNAgent(probe.obs_dim, C.N_ACTIONS)
    try:
        agent.load(args.model)
        ddqn_label = f"DDQN (trained: {args.model.split('/')[-1]})"
    except FileNotFoundError:
        ddqn_label = "DDQN (UNTRAINED - no model found)"
        print(f"!! {args.model} not found - evaluating an untrained net (run train.py first)\n")

    policies = {
        "random": Random(seed=C.SEED),
        "greedy-strict": GreedyStrict(),
        "greedy-aggressive": GreedyAggressive(),
        "greedy-battery-aware": GreedyBatteryAware(),
        ddqn_label: make_ddqn_policy(agent),
    }

    print(f"=== Test day {test_day.day.iloc[0]} | {len(test_day):,} orders | "
          f"{C.N_DRONES} drones ({C.DRONES_PER_WH}/hub) ===\n")
    res = evaluate_on_day(test_day, policies)

    # print sorted by served%
    rows = sorted(res.items(), key=lambda kv: -kv[1]["served_pct"])
    hdr = f"{'policy':28s} {'served%':>8s} {'delivered':>10s} {'expired':>8s} {'stranded':>9s} {'revenue':>9s} {'reward':>9s}"
    print(hdr); print("-" * len(hdr))
    for name, m in rows:
        print(f"{name:28s} {m['served_pct']:8.1f} {m['delivered']:10d} {m['expired']:8d} "
              f"{m['stranded']:9d} {m['revenue']:9.0f} {m['reward']:9.0f}")

    # save csv
    C.RESULTS.mkdir(exist_ok=True)
    with open(C.RESULTS / "eval_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["policy", "served_pct", "delivered", "expired", "stranded", "revenue", "reward"])
        for name, m in rows:
            w.writerow([name, m["served_pct"], m["delivered"], m["expired"],
                        m["stranded"], m["revenue"], m["reward"]])

    # verdict
    greedy = res["greedy-battery-aware"]["served_pct"]
    ddqn = res[ddqn_label]["served_pct"]
    ddqn_str = res[ddqn_label]["stranded"]
    print("\n--- verdict ---")
    print(f"DDQN served {ddqn:.1f}%  vs  battery-aware greedy {greedy:.1f}%  "
          f"({'BEATS' if ddqn > greedy else 'matches' if abs(ddqn-greedy) < 1 else 'below'} greedy)")
    print(f"DDQN stranded {ddqn_str}  (battery safety {'learned' if ddqn_str <= 5 else 'NOT learned'})")


if __name__ == "__main__":
    main()
