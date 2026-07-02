"""
drone_env.py (movable version) — Gymnasium wrapper around the movable engine.

One step() = one ORDER decision; the agent picks (source hub, return hub) or wait (82 actions).
State includes a per-hub demand FORECAST so the agent can pre-position. Battery feasibility,
the coverage floor, and the capacity cap are all enforced by action_mask, so the agent can
never strand a drone or break a guardrail.
"""
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces

import config as C
from engine import Engine

_FCOLS = [f"hub_{i+1}" for i in range(C.N_HUBS)]


class DroneDeliveryEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, day_orders):
        super().__init__()
        self.engine = Engine(day_orders)

        # windowed demand forecast: fwin[t, h] = expected orders near hub h over next horizon
        f = pd.read_csv(C.FORECAST_CSV)[_FCOLS].to_numpy(float)        # (288, 9)
        H = C.FORECAST_HORIZON_SLOTS
        cs = np.vstack([f, np.zeros((H, C.N_HUBS))]).cumsum(axis=0)
        self.fwin = np.zeros_like(f)
        for t in range(C.SLOTS_PER_DAY):
            self.fwin[t] = cs[min(t + H, len(cs) - 1)] - cs[t]

        self.action_space = spaces.Discrete(C.N_ACTIONS)              # 82
        # state: order 9 dist + 2 time + per-hub(idle,batt,occ)=27 + per-hub forecast 9 + global 2
        self.obs_dim = C.N_HUBS + 2 + C.N_HUBS * 3 + C.N_HUBS + 2     # = 49
        self.observation_space = spaces.Box(low=-1.0, high=50.0, shape=(self.obs_dim,), dtype=np.float32)

        self.current_order = None          # (order_idx, dist_array)
        self._todo = []
        self._cur_mask = None

    # ---------- episode ----------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.engine.reset()
        self._todo = list(self.engine.pending)
        self._advance_to_next_decision()
        return self._state(), {}

    def step(self, action):
        action = int(action)
        oid, _ = self.current_order
        reward = 0.0
        dec = C.decode_action(action)
        if dec is not None:
            reward += self.engine.apply_single(oid, dec[0], dec[1])   # one dispatch (source, dest)
        reward += self._advance_to_next_decision()
        done = self.engine.t >= C.SLOTS_PER_DAY
        return self._state(), float(reward * C.REWARD_SCALE), done, False, self.engine.metrics()

    # ---------- driving the engine ----------
    def _advance_to_next_decision(self):
        acc = 0.0
        while True:
            while self._todo:
                oid = self._todo.pop(0)
                if self.engine.o_status[oid] != 1:
                    continue
                mask = self._mask_for(oid)
                if mask[:C.WAIT_ACTION].any():               # a real (source,dest) choice exists
                    self.current_order = (oid, self.engine.dist[oid])
                    self._cur_mask = mask
                    return acc
                # else: no feasible dispatch -> auto-wait this order (don't store)
            if self.engine.t >= C.SLOTS_PER_DAY:
                self.current_order = None
                self._cur_mask = self._wait_only_mask()
                return acc
            r, done = self.engine.tick()
            acc += r
            self._todo = list(self.engine.pending)
            if done and not self._todo:
                self.current_order = None
                self._cur_mask = self._wait_only_mask()
                return acc

    @staticmethod
    def _wait_only_mask():
        mask = np.zeros(C.N_ACTIONS, bool)
        mask[C.WAIT_ACTION] = True
        return mask

    # ---------- per-hub snapshot (shared by state + mask) ----------
    def _hub_snapshot(self):
        e = self.engine
        av = e.available_mask()
        idle = np.zeros(C.N_HUBS, int)
        avgb = np.zeros(C.N_HUBS)
        best = np.full(C.N_HUBS, -1.0)
        for h in range(C.N_HUBS):
            at = np.where(av & (e.d_loc == h))[0]
            if len(at):
                idle[h] = len(at)
                avgb[h] = e.d_batt[at].mean()
                best[h] = e.d_batt[at].max()
        occ = e.occ_by_hub()
        return idle, avgb, best, occ

    # ---------- action mask for a given order ----------
    def _mask_for(self, oid):
        e = self.engine
        idle, _avg, best, occ = self._hub_snapshot()
        d = e.dist[oid]
        need = (d[:, None] + d[None, :]) * C.CONSUMPTION_PCT_PER_KM      # (src, dst) battery need
        valid = np.zeros((C.N_HUBS, C.N_HUBS), bool)
        for s in range(C.N_HUBS):
            if idle[s] == 0:
                continue
            batt_ok = best[s] >= need[s]                                  # vector over dst
            floor_ok = np.ones(C.N_HUBS, bool) if idle[s] > C.COVERAGE_FLOOR else (np.arange(C.N_HUBS) == s)
            cap_ok = (occ < C.HUB_CAPACITY) | (np.arange(C.N_HUBS) == s)
            valid[s] = batt_ok & floor_ok & cap_ok
        mask = np.zeros(C.N_ACTIONS, bool)
        mask[:C.WAIT_ACTION] = valid.reshape(-1)
        mask[C.WAIT_ACTION] = True
        return mask

    def action_mask(self):
        return self._cur_mask if self._cur_mask is not None else self._mask_for(self.current_order[0])

    # ---------- state vector ----------
    def _state(self):
        e = self.engine
        if self.current_order is None:
            return np.zeros(self.obs_dim, np.float32)
        oid, d = self.current_order
        frac = e.t / C.SLOTS_PER_DAY
        ang = 2 * np.pi * frac
        idle, avgb, _best, occ = self._hub_snapshot()
        parts = [
            d / 10.0,
            np.array([np.sin(ang), np.cos(ang)]),
            (idle / C.DRONES_PER_WH),
            (avgb / 100.0),
            (occ / C.HUB_CAPACITY),
            (self.fwin[min(e.t, C.SLOTS_PER_DAY - 1)] / 50.0),          # demand forecast per hub
            np.array([len(e.pending) / 50.0, frac]),
        ]
        return np.concatenate(parts).astype(np.float32)
