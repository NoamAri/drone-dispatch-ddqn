"""
baselines.py (movable version) - non-learning reference policies.

Each returns an 82-action index and obeys the same floor + cap rules as the agent
(via the env's action_mask), so the comparison is fair.

  random-movable        random valid (source, dest)
  greedy-return-source  serve from nearest feasible source, return HOME (= fixed-base behaviour)
  greedy-return-nearest serve from nearest feasible source, return to the hub nearest
                        the delivery - the strongest baseline, THE BAR to beat
  all-hold              never dispatch (reward-wiring sanity check)
"""
import numpy as np
import config as C


class AllHold:
    name = "all-hold"
    def __call__(self, env):
        return C.WAIT_ACTION


class Random:
    name = "random-movable"
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
    def __call__(self, env):
        valid = np.where(env.action_mask())[0]
        return int(self.rng.choice(valid))


class GreedyReturnSource:
    """Nearest feasible source, dest = source (drone returns home). Reference = fixed-base."""
    name = "greedy-return-source"
    def __call__(self, env):
        m = env.action_mask()
        d = env.current_order[1]
        for s in np.argsort(d):
            a = C.encode_action(int(s), int(s))
            if m[a]:
                return a
        return C.WAIT_ACTION


class GreedyReturnNearest:
    """Nearest feasible source; finish at the hub nearest the delivery (myopic positioning).
    Respects floor/cap via the mask, with return-home fallback. THE BAR to beat."""
    name = "greedy-return-nearest"
    def __call__(self, env):
        m = env.action_mask()
        d = env.current_order[1]
        nearest = int(np.argmin(d))
        idle = env.engine.idle_by_hub()
        for s in np.argsort(d):
            s = int(s)
            dest = s if idle[s] <= C.COVERAGE_FLOOR else nearest      # floor -> must return home
            a = C.encode_action(s, dest)
            if m[a]:
                return a
            a_home = C.encode_action(s, s)                            # fallback: return home
            if m[a_home]:
                return a_home
        return C.WAIT_ACTION


BASELINES = {
    "all-hold": AllHold,
    "random-movable": Random,
    "greedy-return-source": GreedyReturnSource,
    "greedy-return-nearest": GreedyReturnNearest,
}


def run_policy(env, policy):
    """Run one full episode (day) with `policy`; return the final metrics dict."""
    env.reset()
    done = False
    info = {}
    while not done:
        _, _, term, trunc, info = env.step(policy(env))
        done = term or trunc
    return info


if __name__ == "__main__":
    import pandas as pd
    from drone_env import DroneDeliveryEnv
    df = pd.read_csv(C.VAL_CSV)
    day = df[df.day == df.day.iloc[0]].reset_index(drop=True)
    env = DroneDeliveryEnv(day)
    print(f"Day {day.day.iloc[0]}: {len(day):,} orders | {C.N_DRONES} drones\n")
    for name, cls in BASELINES.items():
        m = run_policy(env, cls())
        print(f"{name:24s}-> served {m['served_pct']:5.1f}% | delivered {m['delivered']:5d} | "
              f"expired {m['expired']:5d} | stranded {m['stranded']:3d}")
