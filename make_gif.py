"""Side-by-side GIF of greedy vs RL on one multi-cube table, replayed from the arm-sim CSV logs.

Usage: python make_gif.py [table]   (table = m0..m4, default m1)
Writes docs/greedy_vs_rl_<table>.gif
"""
import csv
import shlex
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import torch
from PIL import Image

CUBE_SIZE, PROBE_RADIUS = 0.08, 0.01  # same as scene_cfg.py (importing it needs Isaac Lab)
from strategies import HIT_HEIGHT, MultiBoxEstimate

ROOT = Path(__file__).parent
AREA = ((0.60, 1.00), (-0.15, 0.25))
FPS, HOLD_S = 6, 3
_g = torch.arange(0, 0.48, 0.0025)
CELLS = torch.stack(torch.meshgrid(0.56 + _g, -0.19 + _g, indexing="ij"), -1).reshape(-1, 2)  # 2.5 mm grid


def multi_tables():
    """Cube layouts of bench.sh's MULTI set, in order."""
    lines, grab = [], False
    for ln in (ROOT / "bench.sh").read_text().splitlines():
        if ln.startswith("MULTI=("):
            grab = True
        if grab:
            lines.append(ln)
            if ln.rstrip().endswith(")"):
                break
    body = " ".join(lines).split("(", 1)[1].rsplit(")", 1)[0]
    return [[float(v) for v in s.split()] for s in shlex.split(body)]


def load(name, table):
    with open(ROOT / "logs" / f"explore_{name}_{table}.csv") as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def draw(ax, title, cubes, rows, k):
    ax.clear()
    ax.set_xlim(*AREA[1][::-1])  # robot view: y to the left
    ax.set_ylim(*AREA[0])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for c in cubes:
        ax.add_patch(Rectangle((c[1] - CUBE_SIZE / 2, c[0] - CUBE_SIZE / 2), CUBE_SIZE, CUBE_SIZE,
                               fc="#d9d9d9", ec="#999999", lw=1, zorder=1))
    est = MultiBoxEstimate(PROBE_RADIUS)
    for r in rows[:k]:
        est.add(r["x"], r["y"], r["height"])
    boxes = est.boxes()
    fp = torch.zeros(len(CELLS), dtype=torch.bool)
    for b in boxes:
        fp |= b.footprint(CELLS)
    for b in boxes:
        (x0, x1), (y0, y1) = b.bounds()
        ax.add_patch(Rectangle((y0, x0), y1 - y0, x1 - x0, fill=False, ec="#2a7de1", lw=2, zorder=3))
    for i, r in enumerate(rows[:k]):
        hit = r["height"] > HIT_HEIGHT
        last = i == k - 1
        if hit:
            ax.scatter(r["y"], r["x"], s=40 if last else 14, c="#e8590c", zorder=4,
                       edgecolors="black" if last else "none", linewidths=1)
        else:
            ax.scatter(r["y"], r["x"], s=40 if last else 14, c="black" if last else "#555555",
                       marker="x", zorder=4, linewidths=2 if last else 1)
    truth = torch.zeros(len(CELLS), dtype=torch.bool)
    for c in cubes:
        truth |= ((CELLS[:, 0] - c[0]).abs() <= CUBE_SIZE / 2) & ((CELLS[:, 1] - c[1]).abs() <= CUBE_SIZE / 2)
    iou = ((fp & truth).sum() / (fp | truth).sum()).item()  # rescored with the current grouping rule
    found = len(boxes)
    ax.set_title(f"{title}\npoke {k:2d}   IoU {iou:.2f}   objects {found}", fontsize=12, family="monospace")


def main():
    table = sys.argv[1] if len(sys.argv) > 1 else "m1"
    cubes_flat = multi_tables()[int(table[1:])]
    cubes = list(zip(cubes_flat[0::2], cubes_flat[1::2]))
    runs = [("Greedy (GP straddle)", load("greedy", table)), ("RL (PPO)", load("rl", table))]
    n = max(len(r) for _, r in runs)

    fig, axes = plt.subplots(1, 2, figsize=(8, 4.6), dpi=90)
    fig.suptitle("Finding cubes by touch: grey = truth, blue = estimate, orange = hit, x = miss",
                 fontsize=9, y=0.03, va="bottom")
    frames = []
    for k in range(n + 1):
        for ax, (title, rows) in zip(axes, runs):
            draw(ax, title, cubes, rows, min(k, len(rows)))
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        fig.canvas.draw()
        frames.append(Image.frombuffer("RGBA", fig.canvas.get_width_height(),
                                       fig.canvas.buffer_rgba()).convert("RGB"))
    plt.close(fig)

    out = ROOT / "docs" / f"greedy_vs_rl_{table}.gif"
    out.parent.mkdir(exist_ok=True)
    pal = [f.quantize(colors=64, method=Image.Quantize.MEDIANCUT) for f in frames]
    durations = [1000 // FPS] * (len(pal) - 1) + [HOLD_S * 1000]
    pal[0].save(out, save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=True)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB, {len(pal)} frames)")


if __name__ == "__main__":
    main()
