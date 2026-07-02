"""
diagnostics_ceiling.py - is ~70% the real performance ceiling?

Analysis only, no training. Runs battery-aware greedy on the held-out test day and logs, per slot,
the fleet state and expiries, then splits expired orders into:
  - hard-wall : expired while 0 drones were free during the order's ENTIRE lifetime (unserveable)
  - avoidable : expired even though a drone was free at some slot in its lifetime (a smarter policy
                could have served it)
Also runs a fleet-size sweep to see how served% responds to capacity.
"""
import numpy as np
import pandas as pd
import config as C
from drone_env import DroneDeliveryEnv
from baselines import GreedyBatteryAware, run_policy


def run_with_perslot_log(day):
    """Run battery-aware greedy, logging free-drone count each slot and tracking, for every order,
    whether a drone was EVER free during its pending lifetime."""
    env = DroneDeliveryEnv(day)
    env.reset()
    pol = GreedyBatteryAware()
    eng = env.engine

    n_orders = eng.n_orders
    ever_free_while_pending = np.zeros(n_orders, bool)   # was >=1 drone free during this order's life?
    per_slot = []                                        # (slot, arrivals, free_at_start)
    last_slot = -1

    done = False
    while not done:
        t = eng.t
        if t != last_slot:                               # new slot: snapshot fleet + mark pending orders
            free = int(eng.available_mask().sum())
            arrivals = int((eng.arrival == t).sum())
            per_slot.append((t, arrivals, free))
            if free > 0:
                for oid in eng.pending:                  # any order pending now saw free capacity
                    ever_free_while_pending[oid] = True
            last_slot = t
        _, _, term, trunc, info = env.step(pol(env))
        done = term or trunc

    status = eng.o_status                                # 2 delivered, 3 expired, 4 failed
    expired_ids = np.where(status == 3)[0]
    avoidable = int(ever_free_while_pending[expired_ids].sum())
    hardwall = len(expired_ids) - avoidable
    return info, per_slot, expired_ids, avoidable, hardwall


def fleet_sweep(day, per_hub_values):
    out = []
    for dph in per_hub_values:
        C.DRONES_PER_WH = dph
        C.N_DRONES = C.N_HUBS * dph
        m = run_policy(DroneDeliveryEnv(day), GreedyBatteryAware())
        out.append((dph, C.N_HUBS * dph, m["served_pct"], m["expired"], m["stranded"]))
    return out


if __name__ == "__main__":
    df = pd.read_csv(C.TEST_CSV)
    day = df[df.day == df.day.iloc[0]].reset_index(drop=True)
    base_dph = C.DRONES_PER_WH

    print(f"=== Ceiling diagnostic | test day {day.day.iloc[0]} | {len(day):,} orders | "
          f"{C.N_DRONES} drones ({C.DRONES_PER_WH}/hub) ===\n")

    info, per_slot, expired_ids, avoidable, hardwall = run_with_perslot_log(day)
    total_exp = len(expired_ids)
    print(f"battery-aware greedy: served {info['served_pct']:.1f}% | delivered {info['delivered']} | "
          f"expired {info['expired']} | stranded {info['stranded']}\n")

    print("--- expiry split (the decisive test) ---")
    print(f"total expired orders : {total_exp}")
    print(f"  HARD-WALL (0 drones free during entire life) : {hardwall}  ({100*hardwall/max(1,total_exp):.1f}%)")
    print(f"  AVOIDABLE (a drone was free at some point)    : {avoidable}  ({100*avoidable/max(1,total_exp):.1f}%)")

    # peak concentration
    ps = pd.DataFrame(per_slot, columns=["slot", "arrivals", "free"])
    ps["hour"] = (ps["slot"] * C.SLOT_MIN // 60)
    busy = ps[ps.free == 0]
    print(f"\n--- fleet saturation ---")
    print(f"slots with ZERO free drones : {len(busy)} / {len(ps)} ({100*len(busy)/len(ps):.0f}% of the day)")
    if len(busy):
        print(f"  those zero-free slots span hours: {sorted(busy.hour.unique())}")
    print(f"mean free drones/slot : {ps.free.mean():.1f} of {C.N_HUBS*base_dph}")

    # fleet-size sweep
    print(f"\n--- fleet-size sweep (battery-aware greedy) ---")
    for dph, n, served, exp, st in fleet_sweep(day, [base_dph, 12, 16, 20]):
        print(f"  {dph:2d}/hub ({n:3d} drones) -> served {served:5.1f}% | expired {exp:5d}")
    C.DRONES_PER_WH = base_dph
    C.N_DRONES = C.N_HUBS * base_dph   # restore

    C.RESULTS.mkdir(exist_ok=True)
    ps.to_csv(C.RESULTS / "ceiling_per_slot.csv", index=False)
    print(f"\nper-slot log -> {C.RESULTS/'ceiling_per_slot.csv'}")
    verdict = "H0 (capacity wall)" if avoidable / max(1, total_exp) < 0.10 else "H1 (real headroom)"
    print(f"\nVERDICT: {verdict}  - avoidable share = {100*avoidable/max(1,total_exp):.1f}%")
