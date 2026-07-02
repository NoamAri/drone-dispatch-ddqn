"""
data_prep.py — turn raw NYC TLC trips into ready-to-use drone-delivery orders.

Each taxi trip -> one delivery order, keeping only the neutral facts the env needs:
  WHEN it appears (pickup time -> slot), WHERE it's delivered (dropoff zone + x,y),
  and the straight-line DISTANCE from that address to each of the 9 hubs.
The data does NOT pick a warehouse — that's the agent's decision.

NOTE: this script only matters if you want to rebuild the order CSVs from the raw
TLC parquet (not shipped with the repo — download yellow_tripdata_2024-01.parquet
from the NYC TLC site into data/ first). The processed test_orders.csv is already
committed, so evaluation works without ever running this.

Outputs (to data/):
  train_orders.csv  — 9 mid-week days (Jan 9-11, 16-18, 23-25 2024)
  test_orders.csv   — 1 held-out day  (Jan 30 2024), never seen in training
"""
from pathlib import Path
import numpy as np
import pandas as pd

# ---- config ----
DATA = Path(__file__).resolve().parent / "data"
PARQUET = DATA / "yellow_tripdata_2024-01.parquet"
DEMAND_SCALE = 0.20           # keep 20% of trips -> stresses the fleet harder
SLOT_MIN = 5                  # 5-minute slots -> 288 per day
SEED = 42

TRAIN_DAYS = ["2024-01-09", "2024-01-10", "2024-01-11",
              "2024-01-16", "2024-01-17", "2024-01-18",
              "2024-01-23", "2024-01-24", "2024-01-25"]
TEST_DAYS = ["2024-01-30"]

# ---- load zone + warehouse reference ----
zones = pd.read_csv(DATA / "manhattan_zones_dataset.csv")          # LocationID, Zone, x, y, ...
wh = pd.read_csv(DATA / "warehouses.csv")                          # name, x, y, ...
man_ids = set(zones.LocationID)
zc = zones.set_index("LocationID")

# warehouse order = as listed in warehouses.csv (hub_1 .. hub_9)
HUBS = list(wh[["name", "x", "y"]].itertuples(index=False, name=None))   # [(name,x,y),...]
HUB_COLS = [f"dist_hub_{i+1}" for i in range(len(HUBS))]

def build(days, rng):
    cols = ["tpep_pickup_datetime", "DOLocationID"]   # only time + delivery destination
    df = pd.read_parquet(PARQUET, columns=cols)
    df["t"] = pd.to_datetime(df["tpep_pickup_datetime"])
    df = df[df.DOLocationID.isin(man_ids)]            # delivery must be in Manhattan

    hub_xy = np.array([(x, y) for _, x, y in HUBS])   # (9, 2)
    pieces = []
    for day in days:
        d0 = pd.Timestamp(day)
        sub = df[(df.t >= d0) & (df.t < d0 + pd.Timedelta(days=1))]
        sub = sub.sample(frac=DEMAND_SCALE, random_state=rng).sort_values("t").copy()
        # vectorized: destination coords + name from the zone table
        sub["x"] = zc.loc[sub.DOLocationID, "x"].values
        sub["y"] = zc.loc[sub.DOLocationID, "y"].values
        sub["address"] = zc.loc[sub.DOLocationID, "Zone"].values
        sub["day"] = day
        sub["time"] = sub.t.dt.strftime("%H:%M:%S")
        sub["slot"] = ((sub.t - d0).dt.total_seconds() // (SLOT_MIN * 60)).astype(int)
        sub["zone_id"] = sub.DOLocationID.astype(int)
        # distances to all 9 hubs at once: (n,1,2) - (1,9,2) -> (n,9)
        pts = sub[["x", "y"]].to_numpy()
        d = np.sqrt(((pts[:, None, :] - hub_xy[None, :, :]) ** 2).sum(axis=2))
        for i, col in enumerate(HUB_COLS):
            sub[col] = d[:, i].round(3)
        pieces.append(sub[["day", "time", "slot", "zone_id", "address", "x", "y"] + HUB_COLS])
    res = pd.concat(pieces, ignore_index=True)
    res[["x", "y"]] = res[["x", "y"]].round(3)
    res.insert(0, "order_id", range(len(res)))
    return res

if __name__ == "__main__":
    train = build(TRAIN_DAYS, SEED)
    test = build(TEST_DAYS, SEED + 1)
    train.to_csv(DATA / "train_orders.csv", index=False)
    test.to_csv(DATA / "test_orders.csv", index=False)
    print(f"train_orders.csv: {len(train):,} orders over {len(TRAIN_DAYS)} days")
    print(f"test_orders.csv : {len(test):,} orders over {len(TEST_DAYS)} day")
    print("\nHUB LEGEND (dist_hub_N -> warehouse):")
    for i, (name, x, y) in enumerate(HUBS, 1):
        print(f"  hub_{i}: {name}  ({x}, {y})")
    print("\ncolumns:", list(train.columns))
    print("\nsample rows:")
    print(test.head(4).to_string(index=False))
