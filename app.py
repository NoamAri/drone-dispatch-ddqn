"""
app.py: a visual, clickable tour of the whole project.

    streamlit run app.py

One tab per stage. Each scenario shows: what the world looks like, what changed,
the results (charts + the recorded per-seed grids), and what to conclude.
The "Run it live" tab reproduces any result from the saved models while you watch.
"""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "results" / "figures"

st.set_page_config(page_title="Drone Dispatch RL", layout="wide")

# ---------------------------------------------------------------- scenario metadata
SCENARIOS = {
    "regime1": dict(
        stage="stage2", title="Regime 1: abundant, hard floor",
        folder=ROOT / "stage2_dynamic_hubs" / "regime1_floor4_20km_1h",
        knobs={"coverage floor": "4 (hard rule)", "battery range": "20 km",
               "charge time": "1 h", "hub capacity": "20"},
        expected={"DDQN (learned)": 79.3, "greedy-return-nearest": 77.6,
                  "random": 79.7, "greedy-return-source": 73.2},
        blurb="A hard rule keeps every hub stocked, so fleet distribution is guaranteed "
              "by the environment. Resources are abundant (fast charging).",
        verdict="DDQN beats greedy (+1.7) but ties random. When drones are plentiful "
                "and the rules pre-solve distribution, ANY sensible policy hits the "
                "same throughput ceiling.",
    ),
    "regime2": dict(
        stage="stage2", title="Regime 2: abundant, no floor",
        folder=ROOT / "stage2_dynamic_hubs" / "regime2_nofloor_20km_1h",
        knobs={"coverage floor": "none (soft -30 penalty)", "battery range": "20 km",
               "charge time": "1 h", "hub capacity": "20"},
        expected={"DDQN (learned)": 81.4, "greedy-return-nearest": 80.1,
                  "random": 81.9, "greedy-return-source": 74.1},
        blurb="The hard floor is removed, so keeping hubs covered must now be LEARNED "
              "(an empty hub costs a soft penalty). Otherwise identical to regime 1.",
        verdict="Same picture: DDQN beats greedy (+1.3), ties random. The agent does "
                "learn to keep hubs covered, but that skill is worth nothing extra "
                "under abundance.",
    ),
    "regime3": dict(
        stage="stage2", title="Regime 3: SCARCITY (the decisive test)",
        folder=ROOT / "stage2_dynamic_hubs" / "regime3_nofloor_40km_4h",
        knobs={"coverage floor": "none (soft -30 penalty)", "battery range": "40 km",
               "charge time": "4 h  ← drones become scarce", "hub capacity": "20"},
        expected={"DDQN (learned)": 67.9, "greedy-return-nearest": 69.6,
                  "random": 65.3, "greedy-return-source": 65.3},
        blurb="Slow 4-hour charging makes READY drones scarce, so every dispatch "
              "decision finally matters. (The 40 km range ensures battery distance "
              "isn't the limiter, so scarcity is isolated as the cause.)",
        verdict="The ranking inverts. DDQN now clearly beats random (+2.6, significant): "
                "learning demonstrably works. But myopic greedy beats DDQN (-1.7): "
                "under scarcity, shortest trips conserve the scarce resource better "
                "than anticipation.",
    ),
    "experiment1": dict(
        stage="stage3", title="Experiment 1: moving demand, abundant",
        folder=ROOT / "stage3_synthetic" / "experiment1_20km_1h",
        knobs={"demand": "synthetic, hotspot MOVES (center→east→north)",
               "battery range": "20 km", "charge time": "1 h", "hub capacity": "20"},
        expected={"DDQN (learned)": 77.5, "greedy-return-nearest": 77.8,
                  "random": 77.6, "greedy-return-source": 62.9},
        blurb="The real data's hotspot never moves, so stage 2 gave anticipation "
              "nothing to exploit. Here the hotspot shifts predictably through the "
              "day, built specifically so the forecast-aware agent CAN win.",
        verdict="Three-way tie. Even a predictably moving hotspot buys nothing under "
                "abundant resources.",
    ),
    "experiment2": dict(
        stage="stage3", title="Experiment 2: moving demand + SCARCITY",
        folder=ROOT / "stage3_synthetic" / "experiment2_40km_4h_scarcity",
        knobs={"demand": "synthetic, hotspot MOVES (center→east→north)",
               "battery range": "40 km", "charge time": "4 h  ← scarcity", "hub capacity": "20"},
        expected={"DDQN (learned)": 57.0, "greedy-return-nearest": 60.4,
                  "random": 55.5, "greedy-return-source": 55.1},
        blurb="The sharpest test in the project: scarcity makes positioning matter "
              "most, and the moving hotspot gives anticipation a concrete target. "
              "If DDQN was ever going to beat greedy, it was here.",
        verdict="It didn't. DDQN beats random (+1.5) but loses to greedy (-3.4). "
                "The task is throughput-bound: every reposition flight costs more "
                "deliveries than the better position buys back. That mechanism was "
                "verified with probes. This is the project's central negative result.",
    ),
}

POLICY_ORDER = ["DDQN (learned)", "greedy-return-nearest", "random", "greedy-return-source"]


# ---------------------------------------------------------------- small helpers
def served_chart(expected: dict):
    df = (pd.DataFrame({"policy": list(expected), "served %": list(expected.values())})
          .set_index("policy").loc[[p for p in POLICY_ORDER if p in expected]])
    st.bar_chart(df, horizontal=True, height=220, color="#4C8BF5")


def show_grid(folder: Path):
    v = folder / "validation.csv"
    if not v.exists():
        return
    df = pd.read_csv(v)
    agg = (df.groupby("policy")["served_pct"].agg(["mean", "std", "count"])
             .round(1).rename(columns={"mean": "served % (mean)", "std": "std", "count": "runs"}))
    c1, c2 = st.columns(2)
    with c1:
        st.caption("Recorded result (aggregated from the original run)")
        st.dataframe(agg, width="stretch")
    with c2:
        st.caption("Every individual run (5 seeds × 4 days, as recorded)")
        st.dataframe(df, width="stretch", height=240, hide_index=True)


def image_if_exists(name, caption=""):
    p = FIG / name
    if p.exists():
        st.image(str(p), caption=caption, width="stretch")


def stream_command(cmd, cwd, env=None):
    """Run a command and stream its output into the page."""
    box = st.empty()
    lines = []
    proc = subprocess.Popen(cmd, cwd=str(cwd), env=env, text=True, bufsize=1,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for line in proc.stdout:
        lines.append(line.rstrip("\n"))
        box.code("\n".join(lines[-32:]), language="text")
    proc.wait()
    box.code("\n".join(lines), language="text")
    return proc.returncode


# ---------------------------------------------------------------- header
st.title("Battery-Constrained Drone Dispatch with Double DQN")
st.caption("A transfer study from city-scale taxi dispatching (COX, Liu et al. 2022, IEEE T-ITS). "
           "Master's course project in Reinforcement Learning.")

tab_story, tab_s1, tab_s2, tab_s3, tab_data, tab_run = st.tabs(
    ["The story", "Stage 1: Fixed base", "Stage 2: Free drones",
     "Stage 3: Moving demand", "Explore the data", "Run it live"])

# ---------------------------------------------------------------- story tab
with tab_story:
    left, right = st.columns([3, 2])
    with left:
        st.markdown("""
### The idea in one minute

A central dispatcher must assign **72 delivery drones (9 hubs)** to **~18,000 orders/day**
across Manhattan, driven by real NYC taxi data as a demand proxy. A published paper (COX)
solved the same *structure* for taxis with **Double DQN** and beat greedy. We transfer that
method to drones, which add one thing taxis don't have: a **hard battery constraint**.
A drone sent beyond its battery is stranded and lost for hours.

The project became two questions:

**Q1. How should a hard constraint be represented?** *(Stage 1)*
Encoded as a reward penalty, battery safety is **never learned**: the agent either accepts
strandings or becomes too afraid to fly. Enforced by **action-masking**, the agent
immediately learns a safe policy matching the strong greedy baseline, zero strandings.
→ *Enforce hard constraints in the action space; don't pay-per-violation.*

**Q2. Given freedom to reposition, can RL beat greedy?** *(Stages 2-3)*
We freed the drones (choose landing hub), gave the agent a demand forecast, tested
abundant vs scarce fleets, and even built synthetic data where the demand hotspot
**moves predictably**. Result: DDQN clearly beats random under scarcity, edges greedy under
abundance, but **whenever resources are scarce, myopic greedy wins**. The task is
throughput-bound: shortest trips conserve drone-time and battery better than anticipation.
→ *A robust, mechanistically verified negative result, and the why matters more than the win.*
""")
    with right:
        st.markdown("##### Served % across the five main settings (5 seeds × 4 days)")
        summary = pd.DataFrame({
            "DDQN": [79.3, 81.4, 67.9, 77.5, 57.0],
            "greedy": [77.6, 80.1, 69.6, 77.8, 60.4],
            "random": [79.7, 81.9, 65.3, 77.6, 55.5]},
            index=["S2 abundant+floor", "S2 abundant", "S2 SCARCITY",
                   "S3 moving abundant", "S3 moving SCARCITY"])
        st.bar_chart(summary, height=300)
        st.caption("Abundance → everything ties. Scarcity → greedy wins, DDQN > random.")
        image_if_exists("three_regime_served.png", "The three stage-2 regimes")

    st.divider()
    st.markdown("##### Where everything lives")
    c1, c2, c3, c4 = st.columns(4)
    c1.info("**stage1_fixed_base/**\n\nThe constraint study. Code + model + test day. "
            "One command: `python run.py stage1`")
    c2.info("**stage2_dynamic_hubs/**\n\n3 regime folders (models inside), shared code. "
            "`python run.py stage2 regime3`")
    c3.info("**stage3_synthetic/**\n\n2 experiments on moving demand. "
            "`python run.py stage3 experiment2`")
    c4.info("**results/**\n\nFULL_STORY.md, SUMMARY.csv, all figures. "
            "**presentation/** has the slides.")

# ---------------------------------------------------------------- stage 1 tab
with tab_s1:
    st.subheader("Stage 1. Stationary hubs: how should a hard constraint be represented?")
    l, r = st.columns([3, 2])
    with l:
        st.markdown("""
Drones must return to their **own** hub, so the only decision is *which hub serves each
order* (or wait). The experiment is the **battery constraint's representation**, tested
across four iterations of the same agent:

| iteration | constraint | result |
|---|---|---|
| #2, soft penalty (-50) | learn to avoid stranding | **31.5%** served, **355 stranded** (penalty rationally ignored) |
| #3, harsh penalty (-200) | learn harder | **13.0%** served (agent freezes, barely dispatches) |
| #4, **action-masking**, 1 h charge | infeasible dispatches removed | **69.7%** vs greedy 69.9, **zero strandings** |
| #5, masking, realistic 2 h charge *(shipped model)* | same, harder world | **62.4%** vs greedy 63.0, **zero strandings** |

**Takeaway:** tuning a penalty only trades stranding for timidity. Enforcing the
constraint makes the safe region the *only* region, and the agent finds the
near-optimal policy almost immediately.
""")
        st.caption("Raw iteration logs: results/stage1_iteration_logs/ · "
                   "Reproduce the shipped row: python run.py stage1")
    with r:
        served = {"greedy-battery-aware": 63.0, "DDQN (masked)": 62.4,
                  "greedy-strict": 50.4, "greedy-aggressive": 23.5, "random": 10.1}
        df = pd.DataFrame({"served %": served.values()}, index=served.keys())
        st.bar_chart(df, horizontal=True, height=260, color="#4C8BF5")
        st.caption("Held-out test day, shipped (2 h-charge) world. "
                   "greedy-aggressive ignores battery → 425 strandings; DDQN: zero.")
        image_if_exists("capacity_ceiling.png",
                        "Why nobody exceeds ~63-70%: a fleet-capacity ceiling (more drones → "
                        "higher ceiling, for ANY policy)")

# ---------------------------------------------------------------- stage 2 + 3 tabs
def scenario_tab(keys, intro):
    st.markdown(intro)
    pick = st.radio("Choose a scenario:", keys,
                    format_func=lambda k: SCENARIOS[k]["title"], horizontal=True,
                    key=f"radio_{keys[0]}")
    s = SCENARIOS[pick]
    st.divider()
    l, r = st.columns([2, 3])
    with l:
        st.markdown(f"#### {s['title']}")
        st.markdown(s["blurb"])
        st.table(pd.DataFrame({"setting": s["knobs"].keys(), "value": s["knobs"].values()})
                 .set_index("setting"))
        st.success(f"**Verdict:** {s['verdict']}")
        st.caption(f"Reproduce: `python run.py {s['stage']} {pick}`  (~10-15 min)")
    with r:
        st.markdown("##### Served % (5 seeds × 4 held-out days)")
        served_chart(s["expected"])
        show_grid(s["folder"])


with tab_s2:
    st.subheader("Stage 2. Free-roaming drones on real Manhattan demand")
    scenario_tab(["regime1", "regime2", "regime3"], """
Stage 1 hit a wall: with drones chained to home hubs there is **no repositioning lever**,
so RL can only tie greedy. Here drones are freed: the agent picks **(launch hub, landing
hub)** for every order (82 actions) and sees a **per-hub demand forecast**, so it *can*
pre-position toward future demand. Three worlds, same learner, only the config changes.
""")
    st.divider()
    cols = st.columns(2)
    with cols[0]:
        image_if_exists("manhattan_map.png", "The 9 hubs on Manhattan (demand-weighted k-means)")
    with cols[1]:
        image_if_exists("three_regime_delta.png", "DDQN minus baselines, per regime")

with tab_s3:
    st.subheader("Stage 3. Synthetic moving demand: giving anticipation its best chance")
    scenario_tab(["experiment1", "experiment2"], """
In the real data the demand hotspot **never moves** (Midtown all day). Maybe that's why
anticipation couldn't pay off? So we built a synthetic world where the hotspot **moves
predictably**: Midtown mornings → East Side afternoons → North evenings. Same engine,
same agent, same protocol. If the forecast-aware DDQN can't beat greedy here, it can't
anywhere (in this per-order formulation).
""")
    st.divider()
    image_if_exists("synthetic_moving_demand.png",
                    "The synthetic hotspot through the day: morning / afternoon / evening")

# ---------------------------------------------------------------- data explorer tab
with tab_data:
    st.subheader("Manhattan Orders Explorer: every delivery, every day, hour by hour")
    st.markdown("""
This is the live map of the demand the drones face. Switch between the real Manhattan
data (all 31 January days) and the synthetic moving-demand data (30 March days), pick
any date, and scrub through the hours of that day (or press play) to watch where orders
appear. Hub markers show the 9 warehouses; the hourly bars show the day's volume curve.
In the Synthetic tab you can see the hotspot itself migrate from Midtown to the East
Side to the North as the day goes on, which is exactly what stage 3 was built around.
""")

    @st.cache_data
    def load_explorer():
        return (ROOT / "results" / "orders_explorer.html").read_text(encoding="utf-8")

    explorer_file = ROOT / "results" / "orders_explorer.html"
    if explorer_file.exists():
        st.components.v1.html(load_explorer(), height=860, scrolling=True)
    else:
        st.warning("results/orders_explorer.html not found.")

# ---------------------------------------------------------------- run tab
with tab_run:
    st.subheader("Reproduce any result from the saved models, no training needed")
    st.markdown("""
Every number in this app was recorded from the shipped models and can be regenerated.
**Quick preview** runs 1 seed on 1 day (~1-2 min) so you can see the machinery work;
**full reproduction** runs the complete 5-seeds × 4-days grid (~10-15 min) and matches
the recorded `validation.csv` to the decimal.
""")
    which = st.selectbox("What to run:",
                         ["stage1"] + list(SCENARIOS),
                         format_func=lambda k: "Stage 1: fixed base (~5 min, full only)"
                         if k == "stage1" else SCENARIOS[k]["title"])
    mode = "full"
    if which != "stage1":
        mode = st.radio("Mode:", ["quick preview (~1-2 min)", "full reproduction (~10-15 min)"],
                        horizontal=True)
    if st.button("Run", type="primary"):
        if which == "stage1":
            rc = stream_command([sys.executable, "-u", "evaluate.py"],
                                cwd=ROOT / "stage1_fixed_base")
        else:
            s = SCENARIOS[which]
            env = os.environ.copy()
            shared = s["folder"].parent / "shared"
            env["PYTHONPATH"] = os.pathsep.join([str(s["folder"]), str(shared)])
            cmd = [sys.executable, "-u", str(shared / "eval_saved.py")]
            if mode.startswith("quick"):
                cmd += ["--seeds", "0", "--days", "1", "--random-seeds", "0"]
            rc = stream_command(cmd, cwd=s["folder"], env=env)
        st.success("Done. Compare against the recorded grid in the scenario's tab."
                   ) if rc == 0 else st.error(f"Exited with code {rc}")

st.divider()
st.caption("Repo: README.md for the written version · results/FULL_STORY.md for the complete "
           "narrative · presentation/ for the slides. All models, data, and grids ship in this repo.")
