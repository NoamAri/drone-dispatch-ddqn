# Results

Everything the project measured, in one place.

- **`FULL_STORY.md`** - the complete narrative, start to finish: what was tried at each
  stage, what the numbers said, the probes that verified *why* greedy wins, and what
  would be needed to beat it. Read this for the whole arc in ~10 minutes.
- **`SUMMARY.csv`** - one row per experiment: DDQN / greedy / random served %, deltas,
  seed counts, verdicts. The five 5-seed rows are the authoritative results; the 1-seed
  rows are documented probes.
- **`figures/`** - the plots used in the presentation: the three-regime comparison, the
  capacity ceiling, hub maps, the moving synthetic demand, spatial stationarity of the
  real data, and the random-policy collapse.
- **`stage1_iteration_logs/`** - the recorded evaluation results of stage 1's iteration
  study (#2 soft penalty, #3 harsh penalty, #4 action-masking @1 h charge, #5 masking
  @2 h charge - the shipped model).
- **`orders_explorer.html`** - a self-contained interactive map of all delivery days
  (real + synthetic), browsable hour by hour. Embedded in the app's "Explore the data"
  tab; also opens directly in any browser.

To regenerate any 5-seed number, run the matching command from the repo root
(`python run.py stage2 regime1..3`, `python run.py stage3 experiment1..2`) and compare
against the `validation.csv` shipped in that regime/experiment folder.
