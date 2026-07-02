# Evaluation data (synthetic moving demand)

| file | what it is |
|---|---|
| `val_orders.csv` | the 4 held-out synthetic days (2024-03-25 .. 03-28) every stage-3 number is measured on |
| `demand_forecast.csv` | per-slot, per-hub expected demand under the moving hotspot — the agent's anticipation feature |

Same schema as the real data (`order_id, day, time, slot, zone_id, address, x, y,
dist_hub_1..9`), so the stage-2 code runs unchanged. Orders are drawn hourly from a
Gaussian blob around the active hotspot center (morning: Midtown, afternoon: East Side,
evening: North) plus a citywide baseline, at ~18,000 orders/day following a realistic
daily volume curve.
