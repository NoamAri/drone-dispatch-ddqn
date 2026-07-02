"""
config.py - synthetic experiment 2: scarcity regime (40 km range, 4-hour charge).

Same world as stage 2's scarcity regime, but the orders come from the synthetic
moving-demand data: the hotspot shifts Midtown -> East Side -> North through the
day, giving anticipation something to exploit. Scarcity (slow charge) is where
positioning matters most, so this is the sharpest test of whether moving demand
lets the learned agent finally beat greedy. Only the REGIME block differs from
the other experiment folder; everything else is shared.
"""
from pathlib import Path

# ===================== REGIME-SPECIFIC =====================
COVERAGE_FLOOR = 0               # no hard floor: hubs may empty
EMPTY_HUB_PENALTY = -30.0        # soft penalty per slot for each empty hub
CONSUMPTION_PCT_PER_KM = 2.5     # 40 km full-charge range
CHARGE_RATE_PCT_PER_SLOT = 2.08  # 0 -> 100% in 48 slots (4 hours) -> drones are scarce
BATTERY_RANGE_KM = 40.0
# ==========================================================

# ---------- paths ----------
HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"                  # synthetic held-out days + forecast
VAL_CSV = DATA / "val_orders.csv"            # 4 held-out days (2024-03-25 .. 03-28)
FORECAST_CSV = DATA / "demand_forecast.csv"
MODELS = HERE / "models"                     # ddqn_seed0..4.pth
TRAIN_CSV = DATA / "train_orders.csv"      # not shipped; only needed for retraining
RESULTS = HERE / "results"                   # created only if you retrain

# ---------- space / time ----------
GRID = (6, 10)
REGION_KM = (11.0, 20.0)
SLOT_MIN = 5
SLOTS_PER_DAY = 288

# ---------- drones ----------
SPEED_KMH = 40.0
KM_PER_SLOT = SPEED_KMH * SLOT_MIN / 60.0
DRONES_PER_WH = 8
RESERVE_PCT = 20.0
HARD_FLOOR_PCT = 5.0
STRANDED_PENALTY = -50.0
REPLACEMENT_SLOTS = 24

# ---------- warehouses (name, x_km, y_km) -> order = dist_hub_1 .. dist_hub_9 ----------
WAREHOUSES = [
    ("Midtown Center",        5.756,  7.167),
    ("Upper East Side North", 7.760, 10.093),
    ("Gramercy",              4.789,  4.946),
    ("Lenox Hill West",       7.103,  8.503),
    ("Lincoln Square East",   5.172,  8.660),
    ("East Chelsea",          3.987,  6.344),
    ("Upper West Side North", 6.053, 11.564),
    ("TriBeCa/Civic Center",  3.325,  2.835),
    ("Manhattanville",        7.500, 14.000),
]
N_HUBS = len(WAREHOUSES)
N_DRONES = N_HUBS * DRONES_PER_WH            # 72

# ---------- movable / free-roaming ----------
RETURN_POLICY = "free"
HUB_CAPACITY = 20
FORECAST_HORIZON_SLOTS = 12

# ---------- demand / orders ----------
DEMAND_SCALE = 0.20
ORDER_LIFETIME_SLOTS = 6
ORDER_TIEBREAK = "oldest"
DELIVERY_ZONE = "dropoff"

# ---------- actions: per order -> (source hub, return hub) or wait ----------
N_ACTIONS = N_HUBS * N_HUBS + 1              # 82
WAIT_ACTION = N_HUBS * N_HUBS                # 81


def decode_action(a):
    if a == WAIT_ACTION:
        return None
    return a // N_HUBS, a % N_HUBS


def encode_action(source, ret):
    return source * N_HUBS + ret


# ---------- rewards ----------
REWARD = dict(delivery=10.0, km_cost=0.5, safe_charge=1.0, expired=-5.0, stranded=STRANDED_PENALTY)
REWARD_SCALE = 0.1

# ---------- DDQN hyperparameters (HIDDEN must match the saved models) ----------
GAMMA = 0.99
LR = 3e-4
BUFFER_SIZE = 100_000
BATCH_SIZE = 64
TARGET_SYNC = 1_000
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY_FRAC = 0.6
HIDDEN = (128, 128)
TRAIN_STEPS = 1_000_000
EVAL_EPS = 0.0
SEED = 42
