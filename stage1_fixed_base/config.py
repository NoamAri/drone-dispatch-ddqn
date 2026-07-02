"""
config.py — single source of truth for the drone-dispatch environment and the DDQN agent.
Every physical constant, reward, and hyperparameter lives here; change a knob here and it
changes everywhere.
"""
from pathlib import Path

# ---------- paths (everything is relative to this folder) ----------
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
MODELS = HERE / "models"      # trained networks shipped with the repo
RESULTS = HERE / "results"    # created at runtime for logs / eval output
TRAIN_CSV = DATA / "train_orders.csv"   # only needed for retraining (see README)
TEST_CSV = DATA / "test_orders.csv"     # the held-out test day

# ---------- space ----------
GRID = (6, 10)               # cells (x, y), ~2 km each
REGION_KM = (11.0, 20.0)

# ---------- time ----------
SLOT_MIN = 5                 # minutes per step
SLOTS_PER_DAY = 288          # 24 h / 5 min  -> one episode

# ---------- drones ----------
SPEED_KMH = 40.0
KM_PER_SLOT = SPEED_KMH * SLOT_MIN / 60.0     # 3.33 km per slot
DRONES_PER_WH = 8                             # 9 hubs x 8 = 72 total (tuned: greedy ~70% at 20% demand)
BATTERY_RANGE_KM = 20.0                        # full charge
CONSUMPTION_PCT_PER_KM = 5.0                   # battery % per km
RESERVE_PCT = 20.0                             # planning: can't dispatch below this
HARD_FLOOR_PCT = 5.0                           # never below this -> stranded if it happens mid-flight

# ---------- charging (automatic while idle at home) ----------
CHARGE_RATE_PCT_PER_SLOT = 4.17                # 0 -> 100% in 24 slots (2 h)

# ---------- drone loss / replacement ----------
STRANDED_PENALTY = -50.0                        # reward for stranding a drone mid-flight
REPLACEMENT_SLOTS = 24                          # replacement arrives 2 h later, full battery

# ---------- warehouses (name, x_km, y_km) -- order = dist_hub_1 .. dist_hub_9 ----------
WAREHOUSES = [
    ("Midtown Center",        5.756,  7.167),   # hub_1
    ("Upper East Side North", 7.760, 10.093),   # hub_2
    ("Gramercy",              4.789,  4.946),   # hub_3
    ("Lenox Hill West",       7.103,  8.503),   # hub_4
    ("Lincoln Square East",   5.172,  8.660),   # hub_5
    ("East Chelsea",          3.987,  6.344),   # hub_6
    ("Upper West Side North", 6.053, 11.564),   # hub_7
    ("TriBeCa/Civic Center",  3.325,  2.835),   # hub_8
    ("Manhattanville",        7.500, 14.000),   # hub_9
]
N_HUBS = len(WAREHOUSES)
N_DRONES = N_HUBS * DRONES_PER_WH

# ---------- demand / orders ----------
DEMAND_SCALE = 0.20           # already applied when building train/test CSVs
ORDER_LIFETIME_SLOTS = 6      # auto-expire if not dispatched within 30 min
ORDER_TIEBREAK = "oldest"     # which pending order a drone takes

# ---------- actions ----------
# per pending order (oldest-first): choose which hub launches a drone, or wait
ACTIONS = tuple(f"hub_{i+1}" for i in range(N_HUBS)) + ("wait",)   # 9 hubs + wait = 10
N_ACTIONS = len(ACTIONS)
WAIT_ACTION = N_HUBS          # index of "wait"

# ---------- rewards ----------
REWARD = dict(
    delivery=10.0,
    km_cost=0.5,              # per km flown
    safe_charge=1.0,
    expired=-5.0,
    stranded=STRANDED_PENALTY,
)
# the agent is trained on rewards scaled by this factor (numerical stability — keeps
# Q-values small). Metrics (revenue, 'reward') are reported in RAW units.
REWARD_SCALE = 0.1

# ---------- DDQN hyperparameters ----------
GAMMA = 0.99
LR = 3e-4                    # lowered from 1e-3 for training stability
BUFFER_SIZE = 100_000
BATCH_SIZE = 64
TARGET_SYNC = 1_000          # copy online -> target every N steps
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY_FRAC = 0.6         # decay over first 60% of training (long exploration)
HIDDEN = (128, 128)
TRAIN_STEPS = 500_000
EVAL_EPS = 0.05
SEED = 42
