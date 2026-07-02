"""
baselines.py - non-learning reference policies.

Each policy is a callable: policy(env) -> action (0..N_HUBS-1 = dispatch from that hub,
or WAIT_ACTION). They read the current order + fleet state from the env and decide one
order at a time, exactly like the agent will.

Policies (measured on the test day, 72 drones = 8/hub, 20% demand):
  random              ~11.1%   floor
  greedy_strict       ~70.2%   only the single nearest hub, else wait
  greedy_aggressive   ~30.7%   nearest free hub, ignores battery -> strands (cautionary)
  greedy_battery_aware~69.9%   nearest hub that can finish the round trip   <- primary baseline
  all_hold              0%     dispatch nothing (reward-wiring check)

Run `python baselines.py` to evaluate all of them on the test day.
"""
import numpy as np
import config as C


# ---------- helpers ----------
def _free_hubs(env):
    """boolean array: hub h has >=1 available drone (== action_mask over hubs)."""
    e = env.engine
    avail = e.available_mask()
    return np.array([(avail & (e.d_home == h)).any() for h in range(C.N_HUBS)])


def _best_battery_at(env, hub):
    """battery % of the highest-charged available drone at `hub` (0 if none)."""
    e = env.engine
    idx = np.where(e.available_mask() & (e.d_home == hub))[0]
    return float(e.d_batt[idx].max()) if len(idx) else 0.0


# ---------- policies ----------
class AllHold:
    name = "all-hold"
    def __call__(self, env):
        return C.WAIT_ACTION


class Random:
    name = "random"
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
    def __call__(self, env):
        free = np.where(_free_hubs(env))[0]
        return int(self.rng.choice(free)) if len(free) else C.WAIT_ACTION


class GreedyStrict:
    """Only the single nearest hub; if it has no free drone, wait."""
    name = "greedy-strict"
    def __call__(self, env):
        dist = env.current_order[1]
        h = int(np.argmin(dist))
        return h if _free_hubs(env)[h] else C.WAIT_ACTION


class GreedyAggressive:
    """Nearest hub with ANY free drone (ignores battery -> may strand)."""
    name = "greedy-aggressive"
    def __call__(self, env):
        dist = env.current_order[1]
        free = _free_hubs(env)
        for h in np.argsort(dist):
            if free[h]:
                return int(h)
        return C.WAIT_ACTION


class GreedyBatteryAware:
    """Nearest hub whose best free drone can finish the round trip (never strands)."""
    name = "greedy-battery-aware"
    def __call__(self, env):
        dist = env.current_order[1]
        free = _free_hubs(env)
        for h in np.argsort(dist):
            if not free[h]:
                continue
            need = 2.0 * dist[h] * C.CONSUMPTION_PCT_PER_KM     # round-trip battery %
            if _best_battery_at(env, h) >= need:
                return int(h)
        return C.WAIT_ACTION


# registry for convenience
BASELINES = {
    "all-hold": AllHold,
    "random": Random,
    "greedy-strict": GreedyStrict,
    "greedy-aggressive": GreedyAggressive,
    "greedy-battery-aware": GreedyBatteryAware,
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


# ---------- evaluate all on the test day ----------
if __name__ == "__main__":
    import pandas as pd
    from drone_env import DroneDeliveryEnv

    df = pd.read_csv(C.TEST_CSV)
    day = df[df.day == df.day.iloc[0]]
    env = DroneDeliveryEnv(day)
    print(f"Test day {day.day.iloc[0]}: {len(day):,} orders | "
          f"{C.N_DRONES} drones ({C.DRONES_PER_WH}/hub), demand x{C.DEMAND_SCALE}\n")

    for name, cls in BASELINES.items():
        m = run_policy(env, cls())
        print(f"{name:22s}-> served {m['served_pct']:5.1f}% | delivered {m['delivered']:5d} | "
              f"expired {m['expired']:5d} | stranded {m['stranded']:3d} | reward {m['reward']:.0f}")
