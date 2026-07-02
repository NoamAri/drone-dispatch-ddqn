"""
run.py - one cross-platform entry point for every result in the repo.

Works the same on Windows, macOS, and Linux (no bash needed):

    python run.py stage1                    # fixed base: DDQN vs baselines   (~5 min)
    python run.py stage2 regime1            # dynamic hubs, abundant + floor  (~15 min)
    python run.py stage2 regime2            # dynamic hubs, abundant, no floor
    python run.py stage2 regime3            # dynamic hubs, SCARCITY (key run)
    python run.py stage3 experiment1        # moving demand, abundant
    python run.py stage3 experiment2        # moving demand, SCARCITY (key run)
    python run.py all                       # everything, back to back

Each command evaluates the shipped trained models on held-out days - no training.
Progress is printed as it goes; the final table matches the folder's README.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

SCENARIOS = {
    ("stage2", "regime1"): ROOT / "stage2_dynamic_hubs" / "regime1_floor4_20km_1h",
    ("stage2", "regime2"): ROOT / "stage2_dynamic_hubs" / "regime2_nofloor_20km_1h",
    ("stage2", "regime3"): ROOT / "stage2_dynamic_hubs" / "regime3_nofloor_40km_4h",
    ("stage3", "experiment1"): ROOT / "stage3_synthetic" / "experiment1_20km_1h",
    ("stage3", "experiment2"): ROOT / "stage3_synthetic" / "experiment2_40km_4h_scarcity",
}


def run_stage1():
    print("\n" + "#" * 70)
    print("# STAGE 1 - fixed base (drones return to their own hub)")
    print("#" * 70)
    cwd = ROOT / "stage1_fixed_base"
    return subprocess.call([sys.executable, "-u", "evaluate.py"], cwd=cwd)


def run_scenario(folder: Path):
    print("\n" + "#" * 70)
    print(f"# {folder.parent.name} / {folder.name}")
    print("#" * 70)
    env = os.environ.copy()
    shared = folder.parent / "shared"
    env["PYTHONPATH"] = os.pathsep.join([str(folder), str(shared)])
    return subprocess.call([sys.executable, "-u", str(shared / "eval_saved.py")],
                           cwd=folder, env=env)


def main():
    args = [a.lower() for a in sys.argv[1:]]
    if not args:
        print(__doc__)
        sys.exit(0)

    if args[0] == "all":
        jobs = [run_stage1] + [lambda f=f: run_scenario(f) for f in SCENARIOS.values()]
        for job in jobs:
            if job() != 0:
                sys.exit(1)
        return

    if args[0] == "stage1":
        sys.exit(run_stage1())

    if args[0] in ("stage2", "stage3"):
        picks = args[1:] or [k[1] for k in SCENARIOS if k[0] == args[0]]
        for p in picks:
            folder = SCENARIOS.get((args[0], p))
            if folder is None:
                print(f"Unknown scenario '{p}' for {args[0]}. "
                      f"Options: {[k[1] for k in SCENARIOS if k[0] == args[0]]}")
                sys.exit(1)
            if run_scenario(folder) != 0:
                sys.exit(1)
        return

    print(f"Unknown command '{args[0]}'.")
    print(__doc__)
    sys.exit(1)


if __name__ == "__main__":
    main()
