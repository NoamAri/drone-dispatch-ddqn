"""
drone_env.py - Gymnasium wrapper around the simulation engine.

Turns the slot-based engine into the standard RL loop the agent expects.
KEY IDEA: one env.step() = one ORDER decision (oldest pending order first).
The agent sees that order's situation, picks a hub (0..8) or wait (9); the
wrapper applies it, then fast-forwards the engine to the next order to decide.

  observation : float vector describing the order + fleet + time   (see _state)
  action      : Discrete(10)  -> hub_1..hub_9, or wait
  reward      : points from this decision (+10 -0.5km delivery / -50 strand)
                plus any -5 order expiries that occur while advancing the clock
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

import config as C
from engine import Engine


class DroneDeliveryEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, day_orders):
        super().__init__()
        self._day_orders = day_orders
        self.engine = Engine(day_orders)

        # --- action space: 9 hubs + wait ---
        self.action_space = spaces.Discrete(C.N_ACTIONS)

        # --- observation space ---
        # current order:  9 distances + 2 time (sin,cos)            = 11
        # per hub (x9):   #available, avg battery, #pending          = 27
        # global:         total pending, fraction of day elapsed     = 2
        self.obs_dim = C.N_HUBS + 2 + C.N_HUBS * 3 + 2
        # low=-1 because time-of-day is encoded as sin/cos; high bounded to keep it finite
        self.observation_space = spaces.Box(
            low=-1.0, high=50.0, shape=(self.obs_dim,), dtype=np.float32
        )
        self.current_order = None   # (order_idx, dist_array) being decided
        self._todo = []             # orders still to decide THIS slot (one decision each)

    # ---------------- episode lifecycle ----------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.engine.reset()
        self._todo = list(self.engine.pending)   # orders present at slot 0
        self._advance_to_next_decision()
        return self._state(), {}

    def step(self, action):
        action = int(action)
        oid, _dist = self.current_order
        reward = 0.0

        if action != C.WAIT_ACTION:
            reward += self.engine.apply_single(oid, action)   # one dispatch (no clock advance)
        # if WAIT: leave the order pending; it may be served later or expire

        reward += self._advance_to_next_decision()
        done = self.engine.t >= C.SLOTS_PER_DAY
        terminated = done
        truncated = False
        # the AGENT learns from scaled reward (stability); engine metrics stay in raw units
        return self._state(), float(reward * C.REWARD_SCALE), terminated, truncated, self.engine.metrics()

    # ---------------- driving the engine ----------------
    def _advance_to_next_decision(self):
        """Pick the next order the agent must DECIDE on. The agent is only consulted when at
        least one hub has a free drone (a real choice). If no drone is free, every pending order
        can only "wait" -> the env auto-waits them (no decision, no stored transition) and ticks
        the clock. (Drone availability is fleet-wide, so 'no free drone' applies to all orders.)
        Returns accumulated expiry reward from any ticks."""
        acc = 0.0
        while True:
            # auto-wait rule: if nothing can be dispatched, don't ask the agent this slot
            if self._todo and not self.engine.available_mask().any():
                self._todo = []                           # all remaining orders auto-wait
            # next still-pending order queued for THIS slot (a real decision exists)
            while self._todo:
                oid = self._todo.pop(0)
                if self.engine.o_status[oid] == 1:        # still pending (not served/expired)
                    self.current_order = (oid, self.engine.dist[oid])
                    return acc
            # slot's decisions done -> advance the clock
            if self.engine.t >= C.SLOTS_PER_DAY:
                self.current_order = None
                return acc
            r, done = self.engine.tick()                  # charge / expire / arrivals
            acc += r
            self._todo = list(self.engine.pending)        # orders to decide next slot
            if done and not self._todo:
                self.current_order = None
                return acc

    # ---------------- the state vector ----------------
    def _state(self):
        e = self.engine
        if self.current_order is None:
            return np.zeros(self.obs_dim, dtype=np.float32)
        oid, dist = self.current_order

        # current order: distances to each hub (km) + time of day (sin/cos)
        frac = e.t / C.SLOTS_PER_DAY
        ang = 2 * np.pi * frac
        parts = [dist / 10.0, np.array([np.sin(ang), np.cos(ang)])]

        # per hub: available count, avg battery, pending count (vectorized)
        avail = e.available_mask()
        pend_by_hub = e.pending_counts_by_hub()
        for h in range(C.N_HUBS):
            at_h = avail & (e.d_home == h)
            n_av = int(at_h.sum())
            avg_b = float(e.d_batt[at_h].mean()) / 100.0 if n_av else 0.0
            parts.append(np.array([n_av / C.DRONES_PER_WH, avg_b, pend_by_hub[h] / 20.0]))

        # global: total pending, fraction of day
        parts.append(np.array([len(e.pending) / 50.0, frac]))
        return np.concatenate(parts).astype(np.float32)

    def action_mask(self):
        """Battery-feasible action mask - the hard-constraint enforcement at the heart of the
        study. A hub is valid only if its best free drone can complete the round trip for the
        CURRENT order, so the agent can never choose a dispatch that would strand. 'wait' is
        always valid. (Only the learned agent consults this mask; the baselines use their own
        logic and are unaffected.)"""
        e = self.engine
        avail = e.available_mask()
        mask = np.zeros(C.N_ACTIONS, dtype=bool)
        if self.current_order is not None:
            dist = self.current_order[1]
            for h in range(C.N_HUBS):
                at_h = avail & (e.d_home == h)
                if at_h.any():
                    need = 2.0 * dist[h] * C.CONSUMPTION_PCT_PER_KM      # round-trip battery %
                    if e.d_batt[at_h].max() >= need:                     # best free drone can make it
                        mask[h] = True
        mask[C.WAIT_ACTION] = True
        return mask
