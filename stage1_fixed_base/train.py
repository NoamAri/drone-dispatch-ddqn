"""
train.py — train the Double DQN agent from scratch.

NOTE: the trained models are already shipped in models/, so running this is NOT needed
to reproduce the results — evaluate.py works out of the box. Retraining also requires
data/train_orders.csv (see the README for how to rebuild it with data_prep.py).

One decision = one step. Episodes rotate over the 9 training days. After a warm-up the
agent learns every step; epsilon anneals 1.0 -> 0.05; the target net syncs inside learn().
Periodic greedy evals give a clean learning curve. Outputs go to results/.

Run:
    python train.py                 # full run (TRAIN_STEPS from config)
    python train.py --steps 8000    # short sanity run
"""
import argparse
import csv
import random
import time

import numpy as np
import pandas as pd
import torch

import config as C
from drone_env import DroneDeliveryEnv
from ddqn import DoubleDQNAgent

WARMUP = 1000
EVAL_EVERY = 10_000
CKPT_EVERY = 50_000


def set_seeds(seed=C.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_days(csv_path):
    df = pd.read_csv(csv_path)
    return [df[df.day == d].reset_index(drop=True) for d in sorted(df.day.unique())]


def epsilon(step, total):
    """linear 1.0 -> 0.05 over the first EPS_DECAY_FRAC of training, then fixed."""
    frac = min(1.0, step / (C.EPS_DECAY_FRAC * total))
    return C.EPS_START + frac * (C.EPS_END - C.EPS_START)


def run_episode_greedy(agent, day):
    """one full day with eps=0 (no learning) -> metrics. Used for the learning curve."""
    env = DroneDeliveryEnv(day)
    s = env.reset()[0]
    mask = env.action_mask()
    done = False
    info = {}
    while not done:
        a = agent.act(s, mask, eps=0.0)
        s, _, term, trunc, info = env.step(a)
        mask = env.action_mask()
        done = term or trunc
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=C.TRAIN_STEPS)
    args = ap.parse_args()
    total = args.steps

    set_seeds()
    C.RESULTS.mkdir(exist_ok=True)

    train_days = load_days(C.TRAIN_CSV)
    eval_day = train_days[0]                      # held-out-ish monitor day (a TRAIN day, not test)
    print(f"training: {len(train_days)} days | {total:,} steps | fleet {C.N_DRONES} ({C.DRONES_PER_WH}/hub)")

    # build agent from the env's dimensions
    probe = DroneDeliveryEnv(train_days[0])
    agent = DoubleDQNAgent(probe.obs_dim, C.N_ACTIONS)

    tlog = open(C.RESULTS / "train_log.csv", "w", newline="")
    tw = csv.writer(tlog)
    tw.writerow(["step", "episode", "reward", "served_pct", "delivered", "expired", "stranded", "eps", "loss"])
    elog = open(C.RESULTS / "eval_log.csv", "w", newline="")
    ew = csv.writer(elog)
    ew.writerow(["step", "served_pct", "delivered", "expired", "stranded", "reward"])

    step = 0
    episode = 0
    t0 = time.time()
    last_loss = 0.0
    best_served = -1.0          # track best greedy-eval served% -> keep that model
    while step < total:
        day = train_days[np.random.randint(len(train_days))]
        env = DroneDeliveryEnv(day)
        s = env.reset()[0]
        mask = env.action_mask()
        done = False
        while not done and step < total:
            eps = epsilon(step, total)
            a = agent.act(s, mask, eps)
            s2, r, term, trunc, info = env.step(a)
            mask2 = env.action_mask()
            done = term or trunc
            agent.buffer.push(s, a, r, s2, float(done), mask2)
            s, mask = s2, mask2

            if len(agent.buffer) >= WARMUP:
                loss = agent.learn()
                if loss is not None:
                    last_loss = loss
            step += 1

            if step % EVAL_EVERY == 0:
                m = run_episode_greedy(agent, eval_day)
                ew.writerow([step, m["served_pct"], m["delivered"], m["expired"], m["stranded"], m["reward"]])
                elog.flush()
                tag = ""
                if m["served_pct"] > best_served:        # keep the BEST model, not the last
                    best_served = m["served_pct"]
                    agent.save(C.RESULTS / "ddqn_best.pth")
                    tag = "  <- new best (saved)"
                print(f"  [eval @ {step:>7,}] served {m['served_pct']:5.1f}% | "
                      f"stranded {m['stranded']:3d} | reward {m['reward']:.0f}{tag}")
            if step % CKPT_EVERY == 0:
                agent.save(C.RESULTS / f"ckpt_{step}.pth")

        episode += 1
        tw.writerow([step, episode, round(info["reward"], 1), info["served_pct"],
                     info["delivered"], info["expired"], info["stranded"], round(eps, 3), round(last_loss, 4)])
        tlog.flush()
        if episode % 5 == 0 or step >= total:
            print(f"ep {episode:4d} | step {step:>7,} | served {info['served_pct']:5.1f}% | "
                  f"stranded {info['stranded']:3d} | eps {eps:.2f} | loss {last_loss:.3f} | "
                  f"{step/max(1,time.time()-t0):.0f} steps/s")

    agent.save(C.RESULTS / "ddqn.pth")          # final model
    tlog.close()
    elog.close()
    print(f"\ndone in {time.time()-t0:.0f}s")
    print(f"  final model -> {C.RESULTS/'ddqn.pth'}")
    print(f"  best model  -> {C.RESULTS/'ddqn_best.pth'} (best eval served {best_served:.1f}%)")


if __name__ == "__main__":
    main()
