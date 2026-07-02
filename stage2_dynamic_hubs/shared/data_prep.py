"""
data_prep.py (movable version) — build the demand-forecast table for anticipation.

INCLUDED FOR REFERENCE — the finished demand_forecast.csv already ships in data/, so this
never needs to run to reproduce the results. It exists so the forecast's construction is
transparent: the order CSVs are reused from the fixed-base pipeline (stage 1's data_prep.py,
they're drone-independent), and this script adds only the new piece — demand_forecast.csv,
the per-slot, per-hub expected demand the agent uses to pre-position.

Definition: attribute each TRAIN order to its nearest hub (argmin of dist_hub_*), then
  forecast[slot, hub] = mean over training days of (# orders at that slot whose nearest hub == hub)
Output: data/demand_forecast.csv  (288 slots x 9 hubs).
"""
import sys
import numpy as np
import pandas as pd
import config as C

HUB_COLS = [f"dist_hub_{i+1}" for i in range(C.N_HUBS)]
SMOOTH_WINDOW = 3        # light rolling smoothing over slots (knob; 1 = none)


def build_forecast():
    if not C.TRAIN_CSV.exists():
        sys.exit(f"ERROR: {C.TRAIN_CSV} not found. Build the order CSVs first "
                 f"(stage 1's data_prep.py; training data is not shipped with the repo).")
    df = pd.read_csv(C.TRAIN_CSV)

    # nearest hub per order = argmin of its distances to the 9 hubs
    dist = df[HUB_COLS].to_numpy()
    df = df.assign(nearest_hub=dist.argmin(axis=1))          # 0..8

    n_days = df["day"].nunique()
    # count orders per (slot, nearest_hub), then average across the training days
    counts = (df.groupby(["slot", "nearest_hub"]).size()
                .unstack(fill_value=0)
                .reindex(index=range(C.SLOTS_PER_DAY), columns=range(C.N_HUBS), fill_value=0))
    forecast = counts / n_days                                # mean orders per slot per hub

    if SMOOTH_WINDOW > 1:                                     # light smoothing to reduce noise
        forecast = forecast.rolling(SMOOTH_WINDOW, center=True, min_periods=1).mean()

    forecast.columns = [f"hub_{i+1}" for i in range(C.N_HUBS)]
    forecast.index.name = "slot"
    return forecast.round(3), n_days


if __name__ == "__main__":
    forecast, n_days = build_forecast()
    C.FORECAST_CSV.parent.mkdir(exist_ok=True)
    forecast.to_csv(C.FORECAST_CSV)
    print(f"demand_forecast.csv written: {forecast.shape[0]} slots x {forecast.shape[1]} hubs "
          f"(averaged over {n_days} training days)")
    print(f"  total expected orders/day: {forecast.to_numpy().sum():.0f}")
    # peek: peak slot and its per-hub expectation
    peak_slot = int(forecast.sum(axis=1).idxmax())
    print(f"  peak slot {peak_slot} (~{peak_slot*5//60:02d}:{peak_slot*5%60:02d}), "
          f"expected/hub: {forecast.loc[peak_slot].round(1).to_dict()}")
