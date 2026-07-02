"""
engine.py (movable version) — pure simulation, drones may finish at a CHOSEN hub.

Extends the fixed-base engine with free-roaming returns + two guardrails:
  - coverage floor : a hub with <= COVERAGE_FLOOR idle drones must send drones home (no empty hubs)
  - capacity cap   : a hub holds at most HUB_CAPACITY drones (idle + inbound), reserved on dispatch
Occupancy is DERIVED from the drone arrays (no separate counters), so reservations are automatic:
a drone in flight toward hub h (d_avail>t, d_dest==h) is counted as inbound to h.

No RL here — the Gymnasium wrapper and the 82-action encoding live in drone_env.py.
"""
import math
import numpy as np
import pandas as pd
import config as C

HUB_COLS = [f"dist_hub_{i+1}" for i in range(C.N_HUBS)]


class Engine:
    def __init__(self, day_orders: pd.DataFrame):
        d = day_orders.sort_values("slot").reset_index(drop=True)
        self.dist = d[HUB_COLS].to_numpy(float)          # (n_orders, 9) km delivery<->each hub
        self.arrival = d["slot"].to_numpy(int)
        self.nearest_hub = self.dist.argmin(axis=1)
        self.n_orders = len(d)
        self._by_slot = {}
        for i, s in enumerate(self.arrival):
            self._by_slot.setdefault(int(s), []).append(i)
        self.reset()

    # ---------------- lifecycle ----------------
    def reset(self):
        n = C.N_DRONES
        self.d_loc = np.repeat(np.arange(C.N_HUBS), C.DRONES_PER_WH)   # current hub
        self.d_dest = self.d_loc.copy()                               # where a flying drone heads (==loc when idle)
        self.d_batt = np.full(n, 100.0)
        self.d_avail = np.zeros(n, dtype=int)                        # slot it's free (in flight until then)
        self.d_lost_until = np.full(n, -1, dtype=int)
        self.t = 0
        self.o_status = np.zeros(self.n_orders, dtype=int)           # 0 unborn 1 pending 2 delivered 3 expired 4 failed
        self.pending = []
        self.delivered = self.expired = self.stranded = 0
        self.empty_hub_slots = 0
        self.revenue = 0.0
        self.reward_total = 0.0
        self._arrive(0)
        return self

    def _arrive(self, slot):
        for i in self._by_slot.get(int(slot), []):
            self.o_status[i] = 1
            self.pending.append(int(i))

    # ---------------- occupancy / availability ----------------
    def available_mask(self):
        return (self.d_lost_until < 0) & (self.d_avail <= self.t)    # idle, at d_loc, charging

    def inflight_mask(self):
        return (self.d_lost_until < 0) & (self.d_avail > self.t)

    def idle_by_hub(self):
        av = self.available_mask()
        return np.array([int((av & (self.d_loc == h)).sum()) for h in range(C.N_HUBS)])

    def occ_by_hub(self):
        av = self.available_mask()
        fl = self.inflight_mask()
        idle = np.array([int((av & (self.d_loc == h)).sum()) for h in range(C.N_HUBS)])
        inbound = np.array([int((fl & (self.d_dest == h)).sum()) for h in range(C.N_HUBS)])
        return idle + inbound

    def available_by_hub(self):
        av = self.available_mask()
        out = []
        for h in range(C.N_HUBS):
            idx = np.where(av & (self.d_loc == h))[0]
            out.append(list(idx[np.argsort(-self.d_batt[idx])]))      # highest battery first
        return out

    def first_pending(self):
        return self.pending[0] if self.pending else None

    # ---------------- one dispatch (no clock advance) ----------------
    def apply_single(self, oid, source, dest):
        """Dispatch a drone source -> delivery(oid) -> dest. Returns reward. Defensive validation
        (the action mask in the wrapper should already guarantee feasibility)."""
        if self.o_status[oid] != 1:
            return 0.0
        av = self.available_mask()
        at_src = np.where(av & (self.d_loc == source))[0]
        if len(at_src) == 0:
            return 0.0                                                # no drone here -> no-op (wait)
        idle_src = len(at_src)
        # coverage floor: a low hub must send drones home
        if idle_src <= C.COVERAGE_FLOOR and dest != source:
            return 0.0                                                # invalid -> no-op
        # capacity cap: destination must have room (idle + inbound < cap)
        if dest != source and self.occ_by_hub()[dest] >= C.HUB_CAPACITY:
            return 0.0                                                # full -> no-op

        drone = int(at_src[np.argmax(self.d_batt[at_src])])           # highest-battery drone at source
        flight_km = self.dist[oid, source] + self.dist[oid, dest]
        need = flight_km * C.CONSUMPTION_PCT_PER_KM
        flight = max(1, math.ceil(flight_km / C.KM_PER_SLOT))
        self.pending.remove(oid)

        if self.d_batt[drone] >= need:                               # success
            self.d_batt[drone] -= need
            self.d_avail[drone] = self.t + flight
            self.d_dest[drone] = dest                                # reserves a slot at dest (counted as inbound)
            r = C.REWARD["delivery"] + C.REWARD["safe_charge"] - C.REWARD["km_cost"] * flight_km
            self.revenue += C.REWARD["delivery"]
            self.delivered += 1
            self.o_status[oid] = 2
        else:                                                        # strands
            self.d_batt[drone] = 0.0
            self.d_lost_until[drone] = self.t + C.REPLACEMENT_SLOTS
            self.d_dest[drone] = source                              # replacement will appear at the source hub
            self.d_avail[drone] = 10**9
            r = C.REWARD["stranded"]
            self.stranded += 1
            self.o_status[oid] = 4
        self.reward_total += r
        return r

    # ---------------- advance one slot ----------------
    def tick(self):
        r = 0.0
        self.t += 1
        self._arrive(self.t)
        # flying drones that arrive this slot land at their destination
        landed = (self.d_lost_until < 0) & (self.d_avail == self.t)
        self.d_loc[landed] = self.d_dest[landed]
        # expire stale pending orders
        still = []
        for oid in self.pending:
            if self.t - self.arrival[oid] >= C.ORDER_LIFETIME_SLOTS:
                self.o_status[oid] = 3
                self.expired += 1
                r += C.REWARD["expired"]
            else:
                still.append(oid)
        self.pending = still
        # charge idle drones at their current hub
        idle = self.available_mask()
        self.d_batt[idle] = np.minimum(100.0, self.d_batt[idle] + C.CHARGE_RATE_PCT_PER_SLOT)
        # replacements arrive (at the source hub stored in d_dest), full battery
        back = (self.d_lost_until == self.t)
        if back.any():
            self.d_batt[back] = 100.0
            self.d_loc[back] = self.d_dest[back]
            self.d_avail[back] = self.t
            self.d_lost_until[back] = -1
        # soft penalty for each hub left empty (no drones present or inbound)
        empties = int((self.occ_by_hub() == 0).sum())
        if empties:
            r += C.EMPTY_HUB_PENALTY * empties
            self.empty_hub_slots += empties
        self.reward_total += r
        done = self.t >= C.SLOTS_PER_DAY
        return r, done

    def step(self, decisions: dict):
        """decisions: {order_idx: (source, dest) or None(wait)}. Apply oldest-first, then tick."""
        r = 0.0
        for oid in sorted(decisions, key=lambda i: self.arrival[i]):
            dec = decisions[oid]
            if dec is not None:
                r += self.apply_single(oid, int(dec[0]), int(dec[1]))
        re, done = self.tick()
        return r + re, done, self.metrics()

    def metrics(self):
        appeared = int((self.o_status >= 1).sum())
        alive = self.d_lost_until < 0
        return dict(slot=self.t, appeared=appeared,
                    delivered=self.delivered, expired=self.expired, stranded=self.stranded,
                    served_pct=round(100 * self.delivered / max(1, appeared), 1),
                    revenue=round(self.revenue, 1), reward=round(self.reward_total, 1),
                    empty_hub_slots=self.empty_hub_slots,
                    mean_batt=round(float(self.d_batt[alive].mean()), 1) if alive.any() else 0.0)

    # invariant check (for tests)
    def check_invariants(self):
        occ = self.occ_by_hub()
        lost = int((self.d_lost_until >= 0).sum())
        assert occ.sum() + lost == C.N_DRONES, (occ.sum(), lost)
        assert (occ <= C.HUB_CAPACITY).all(), occ.max()


# ---------------- smoke test (no RL) ----------------
if __name__ == "__main__":
    df = pd.read_csv(C.VAL_CSV)
    day = df[df.day == df.day.iloc[0]].reset_index(drop=True)
    print(f"Day {day.day.iloc[0]}: {len(day):,} orders | {C.N_DRONES} drones ({C.DRONES_PER_WH}/hub)\n")

    def feasible(eng, oid, src, dst):
        idx = np.where(eng.available_mask() & (eng.d_loc == src))[0]
        if len(idx) == 0:
            return False
        need = (eng.dist[oid, src] + eng.dist[oid, dst]) * C.CONSUMPTION_PCT_PER_KM
        return eng.d_batt[idx].max() >= need

    def run(name, choose):
        eng = Engine(day)
        done = False
        checks = 0
        while not done:
            dec = {}
            for oid in list(eng.pending):
                dec[oid] = choose(eng, oid)
            _, done, m = eng.step(dec)
            eng.check_invariants()
            checks += 1
        print(f"{name:28s}-> served {m['served_pct']:5.1f}% | delivered {m['delivered']:5d} | "
              f"expired {m['expired']:5d} | stranded {m['stranded']:3d}   (invariants ok x{checks})")

    # all-hold: never dispatch, everything should expire
    run("all-hold", lambda e, o: None)

    # return-to-SOURCE greedy (dest = source), the fixed-base behaviour
    def gsrc(e, o):
        for h in np.argsort(e.dist[o]):
            if feasible(e, o, h, h):
                return (int(h), int(h))
        return None
    run("greedy return-to-source", gsrc)

    # return-to-NEAREST greedy: serve from nearest feasible source, finish at the hub
    # nearest to the delivery point (respecting the floor and the capacity cap)
    def gnear(e, o):
        nearest = int(np.argmin(e.dist[o]))
        for h in np.argsort(e.dist[o]):
            if feasible(e, o, h, nearest):
                if e.idle_by_hub()[h] <= C.COVERAGE_FLOOR:
                    dest = h            # source hub is low -> must return home
                else:
                    dest = nearest
                if e.occ_by_hub()[dest] < C.HUB_CAPACITY or dest == h:
                    return (int(h), int(dest))
        return None
    run("greedy return-to-nearest", gnear)
