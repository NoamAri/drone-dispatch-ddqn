# Evaluation data (real Manhattan demand)

| file | what it is |
|---|---|
| `val_orders.csv` | the 4 held-out evaluation days (Jan 26/29/30/31, 2024), 20% demand sample - the days every stage-2 number is measured on |
| `demand_forecast.csv` | per-slot, per-hub expected demand (mean over the 9 training days) - the anticipation feature in the agent's state |
| `manhattan_zones_dataset.csv` | taxi zone id -> name + km-frame coordinates |

Each order row: `order_id, day, time, slot, zone_id, address, x, y, dist_hub_1..9`.
Orders derive from NYC TLC Yellow-Taxi trips (Jan 2024, Manhattan): pickup time = order
arrival, dropoff zone centroid = delivery address. The raw parquet (~50 MB) is not
shipped; `shared/data_prep.py` + stage 1's `data_prep.py` document the full pipeline.
