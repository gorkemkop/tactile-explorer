"""Compare exploration strategies from logs/explore_<strategy>.csv: shape accuracy vs pokes and vs time.

Run:  ~/isaac_ws/env_isaaclab/bin/python ~/isaac_ws/tactile_explorer/bench_plot.py [p|c]
       p = cube near the middle (default), c = cube in the corners
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LOG_DIR = Path(__file__).parent / "logs"
STYLE = {"serpentine": ("#8a8d93", "Serpentine (thesis sweep)"),
         "greedy-nearest": ("#f2a477", "Greedy, nearest-first search"),
         "greedy": ("#ff4f00", "Greedy, spread-out search")}
SET = sys.argv[1] if len(sys.argv) > 1 else "p"
TARGET = 0.6

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
for name, (color, label) in STYLE.items():
    paths = sorted(LOG_DIR.glob(f"explore_{name}_{SET}[0-9]*.csv")) or [LOG_DIR / f"explore_{name}.csv"]
    runs = [list(csv.DictReader(open(p))) for p in paths if p.exists()]
    if not runs:
        continue
    n = min(len(r) for r in runs)
    for r in runs:  # each cube position, thin
        a1.plot([int(x["poke"]) for x in r], [float(x["iou"]) for x in r], color=color, lw=0.7, alpha=0.35)
    k = list(range(1, n + 1))
    iou = [sum(float(r[i]["iou"]) for r in runs) / len(runs) for i in range(n)]
    t = [sum(float(r[i]["sim_time_s"]) for r in runs) / len(runs) for i in range(n)]
    a1.plot(k, iou, color=color, lw=3, label=f"{label}, mean of {len(runs)} cube positions")
    a2.plot(t, iou, color=color, lw=3, label=label)
    reached = sum(any(float(x["iou"]) >= TARGET for x in r) for r in runs)
    print(f"{name:10s}: mean IoU {iou[11]:.2f} @12, {iou[19]:.2f} @20, {iou[-1]:.2f} @{n} pokes | "
          f"reached IoU {TARGET} in {reached}/{len(runs)} runs | mean sim time {t[-1]:.0f} s")

for ax, xl in ((a1, "pokes"), (a2, "sim time [s]")):
    ax.axhline(TARGET, color="#444", ls=":", lw=1)
    ax.set_xlabel(xl)
    ax.set_ylabel("shape accuracy (footprint IoU)")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
a1.legend(loc="upper left")
fig.suptitle("Finding a cube by touch: blind sweep vs active exploration (UR10e, wrist F/T only)")
fig.tight_layout()
fig.savefig(LOG_DIR / f"bench_iou_{SET}.png", dpi=130)
print(f"saved {LOG_DIR / f'bench_iou_{SET}.png'}")
