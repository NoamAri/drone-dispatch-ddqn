"""
engine.py - the pure simulation engine (plain Python, no RL here).

World rules it implements:
  - time advances in 5-minute slots, 288 per day (one day = one episode)
  - 72 drones live at 9 home hubs and start each day at 100% battery
  - each order may be served from ANY hub the dispatcher picks, not just the nearest
  - a trip is a round trip: 2 x dist(chosen hub, delivery address)
  - battery drains per km flown and recharges automatically while idle at home
  - a dispatch whose round trip exceeds the drone's battery STRANDS it: the drone is
    lost, a big penalty is paid, and a replacement only arrives hours later
  - an order that sits unserved for 6 slots (30 min) expires at a small penalty
  - rewards: +10 delivery, -0.5/km flown, +1 safe return, -5 expiry, -50 stranding

The engine does NOT build a state vector or define the action encoding - that is the
Gymnasium wrapper's job (drone_env.py). A policy interacts with the engine through
pending_orders(), available_by_hub(), and step().
"""
import math
import numpy as np
import pandas as pd
import config as C

HUB_COLS = [f"dist_hub_{i+1}" for i in range(C.N_HUBS)]


class Engine:
    def __init__(self, day_orders: pd.DataFrame):
        """day_orders: rows for ONE day, sorted by slot; needs columns slot, x, y, dist_hub_1..9."""
        d = day_orders.sort_values("slot").reset_index(drop=True)
        self.dist = d[HUB_COLS].to_numpy(float)        # (n_orders, 9) km to each hub
        self.arrival = d["slot"].to_numpy(int)         # arrival slot per order
        self.nearest_hub = np.argmin(self.dist, axis=1)  # precomputed bucket per order
        self.n_orders = len(d)
        # group order indices by arrival slot for O(1) arrivals
        self._by_slot = {}
        for i, s in enumerate(self.arrival):
            self._by_slot.setdefault(int(s), []).append(i)
        self.reset()

    # ---------- lifecycle ----------
    def reset(self):
        n = C.N_DRONES
        self.d_home = np.repeat(np.arange(C.N_HUBS), C.DRONES_PER_WH)   # home hub per drone
        self.d_batt = np.full(n, 100.0)                                 # battery %
        self.d_avail = np.zeros(n, dtype=int)                          # slot it's free at home
        self.d_lost_until = np.full(n, -1, dtype=int)                  # -1 = not lost
        self.t = 0
        self.o_status = np.zeros(self.n_orders, dtype=int)            # 0 unborn 1 pending 2 delivered 3 expired 4 failed
        self.pending = []                                             # order indices currently pending
        self.delivered = self.expired = self.stranded = 0
        self.revenue = 0.0
        self.reward_total = 0.0
        self._arrive(0)
        return self

    def _arrive(self, slot):
        for i in self._by_slot.get(int(slot), []):
            self.o_status[i] = 1
            self.pending.append(int(i))        # pending stays in arrival order

    # ---------- queries a policy can use ----------
    def available_mask(self):
        return (self.d_lost_until < 0) & (self.d_avail <= self.t)

    def available_by_hub(self):
        """list per hub of available drone indices, sorted by battery (highest first)."""
        avail = self.available_mask()
        out = []
        for h in range(C.N_HUBS):
            idx = np.where(avail & (self.d_home == h))[0]
            idx = idx[np.argsort(-self.d_batt[idx])]
            out.append(list(idx))
        return out

    def first_pending(self):
        """oldest pending order index, or None. (pending is kept in arrival order.)"""
        return self.pending[0] if self.pending else None

    def pending_orders(self):
        """oldest-first list of (order_idx, dist_to_each_hub). (pending already in arrival order.)"""
        return [(i, self.dist[i]) for i in self.pending]

    def pending_counts_by_hub(self):
        """how many pending orders fall in each hub's nearest bucket (vectorized)."""
        if not self.pending:
            return np.zeros(C.N_HUBS, dtype=int)
        return np.bincount(self.nearest_hub[self.pending], minlength=C.N_HUBS)

    # ---------- one dispatch (no clock advance) ----------
    def apply_single(self, oid, hub):
        """Dispatch one drone from `hub` to serve order `oid`. Returns the reward.
        Picks the highest-battery available drone at that hub. Does NOT advance the clock."""
        if self.o_status[oid] != 1:
            return 0.0
        avail = self.available_mask() & (self.d_home == hub)
        idx = np.where(avail)[0]
        if len(idx) == 0:
            return 0.0                                   # no drone there -> no-op (treated as wait)
        drone = int(idx[np.argmax(self.d_batt[idx])])    # highest-battery drone at this hub
        round_dist = 2.0 * self.dist[oid, hub]
        round_batt = round_dist * C.CONSUMPTION_PCT_PER_KM
        flight = max(1, math.ceil(round_dist / C.KM_PER_SLOT))
        self.pending.remove(oid)
        if self.d_batt[drone] >= round_batt:                          # success
            self.d_batt[drone] -= round_batt
            self.d_avail[drone] = self.t + flight
            r = C.REWARD["delivery"] + C.REWARD["safe_charge"] - C.REWARD["km_cost"] * round_dist
            self.revenue += C.REWARD["delivery"]
            self.delivered += 1
            self.o_status[oid] = 2
        else:                                                         # strands
            self.d_batt[drone] = 0.0
            self.d_lost_until[drone] = self.t + C.REPLACEMENT_SLOTS
            self.d_avail[drone] = 10**9
            r = C.REWARD["stranded"]
            self.stranded += 1
            self.o_status[oid] = 4
        self.reward_total += r
        return r

    # ---------- advance the clock one slot ----------
    def tick(self):
        """Advance one 5-min slot: arrivals, expiry, charging, replacements. Returns (reward, done)."""
        r = 0.0
        self.t += 1
        self._arrive(self.t)

        # expire orders that ran out of patience (had ORDER_LIFETIME_SLOTS chances)
        still = []
        for oid in self.pending:
            if self.t - self.arrival[oid] >= C.ORDER_LIFETIME_SLOTS:
                self.o_status[oid] = 3
                self.expired += 1
                r += C.REWARD["expired"]
            else:
                still.append(oid)
        self.pending = still

        # charge drones sitting at home (auto, slow)
        home_idle = self.available_mask()
        self.d_batt[home_idle] = np.minimum(100.0, self.d_batt[home_idle] + C.CHARGE_RATE_PCT_PER_SLOT)

        # replacements arrive at home, full battery
        back = (self.d_lost_until == self.t)
        if back.any():
            self.d_batt[back] = 100.0
            self.d_avail[back] = self.t
            self.d_lost_until[back] = -1

        self.reward_total += r
        done = self.t >= C.SLOTS_PER_DAY
        return r, done

    # ---------- one full slot (dispatch all decisions, then advance) ----------
    def step(self, decisions: dict):
        """Convenience for slot-based policies: apply all decisions (oldest first), then tick."""
        r = 0.0
        for oid in sorted(decisions, key=lambda i: self.arrival[i]):
            a = decisions[oid]
            if a != C.WAIT_ACTION:
                r += self.apply_single(oid, int(a))
        re, done = self.tick()
        return r + re, done, self.metrics()

    def metrics(self):
        appeared = int((self.o_status >= 1).sum())
        alive = self.d_lost_until < 0
        mean_batt = round(float(self.d_batt[alive].mean()), 1) if alive.any() else 0.0
        return dict(slot=self.t, appeared=appeared,
                    delivered=self.delivered, expired=self.expired, stranded=self.stranded,
                    served_pct=round(100 * self.delivered / max(1, appeared), 1),
                    revenue=round(self.revenue, 1), reward=round(self.reward_total, 1),
                    mean_batt=mean_batt,
                    drones_out=int((~self.available_mask() & (self.d_lost_until < 0)).sum()),
                    drones_lost=int((self.d_lost_until >= 0).sum()))


# ---------------- smoke test: run three trivial policies on the test day ----------------
if __name__ == "__main__":
    df = pd.read_csv(C.TEST_CSV)
    day = df[df.day == df.day.iloc[0]]
    print(f"Test day {day.day.iloc[0]}: {len(day):,} orders\n")

    def run(policy_name, choose):
        eng = Engine(day)
        done = False
        while not done:
            decisions = {}
            hubs = eng.available_by_hub()
            for oid, dist in eng.pending_orders():
                decisions[oid] = choose(oid, dist, hubs)
            _, done, m = eng.step(decisions)
        print(f"{policy_name:16s} -> served {m['served_pct']:5.1f}% | "
              f"delivered {m['delivered']:4d} | expired {m['expired']:4d} | "
              f"stranded {m['stranded']:3d} | revenue {m['revenue']:.0f} | reward {m['reward']:.0f}")

    rng = np.random.default_rng(0)
    # all-hold: never dispatch -> everything should expire
    run("all-hold", lambda oid, dist, hubs: C.WAIT_ACTION)
    # random: pick a random hub that has a drone, else wait
    def rand_choice(oid, dist, hubs):
        cands = [h for h in range(C.N_HUBS) if hubs[h]]
        return rng.choice(cands) if cands else C.WAIT_ACTION
    run("random-hub", rand_choice)
    # nearest available hub (a sanity 'greedy-ish' reference)
    def nearest(oid, dist, hubs):
        order = np.argsort(dist)
        for h in order:
            if hubs[h]:
                return int(h)
        return C.WAIT_ACTION
    run("nearest-avail", nearest)
