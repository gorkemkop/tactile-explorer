"""GIF of one recorded search-and-clear run: 3D view on the left, what the robot knows on the right.

    python explore.py ... --clear --tag _clear_m0 --record logs/rec_clear_m0      (writes frames + CSV)
    python make_run_gif.py clear_m0 0.67 -0.08 0.92 -0.04 0.82 0.17               (tag, then the cube positions)
Writes docs/search_and_<stage>.gif
"""
import csv
import sys

import matplotlib.pyplot as plt
from PIL import Image

from make_gif import ROOT, draw

SEARCH_FRAMES_PER_POKE = 2   # the search is a time lapse
CLEAR_STEP = 5               # keep every 5th recorded frame (1 s of sim)
SEARCH_MS, CLEAR_MS, HOLD_MS = 90, 100, 3000
HEIGHT = 400


def pick_frames(rows):
    """Frame rows to show, with their display time."""
    out = []
    search = [r for r in rows if r["stage"] == "search"]
    for k in range(max(int(r["poke"]) for r in search) + 1):
        group = [r for r in search if int(r["poke"]) == k]  # from touch k until touch k + 1
        for j in range(min(SEARCH_FRAMES_PER_POKE, len(group))):
            out.append((group[j * len(group) // SEARCH_FRAMES_PER_POKE], SEARCH_MS))
    after = [r for r in rows if r["stage"] != "search"]
    return out + [(r, CLEAR_MS) for r in after[::CLEAR_STEP]] + [(after[-1], HOLD_MS)]


def main():
    tag, xy = sys.argv[1], [float(v) for v in sys.argv[2:]]
    cubes = list(zip(xy[0::2], xy[1::2]))
    rec = ROOT / "logs" / f"rec_{tag}"
    with open(rec / "frames.csv") as fh:
        rows = list(csv.DictReader(fh))
    with open(ROOT / "logs" / f"explore_rl_{tag}.csv") as fh:
        touches = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(fh)]

    fig, ax = plt.subplots(figsize=(HEIGHT * 0.8 / 100, HEIGHT / 100), dpi=100)
    panels, frames, times = {}, [], []
    for r, ms in pick_frames(rows):
        key = (int(r["poke"]), r["stage"])
        if key not in panels:
            draw(ax, "Searching by touch" if key[1] == "search" else "Clearing the table", cubes, touches, key[0])
            ax.invert_xaxis()  # draw() looks from the robot, the 3D camera faces it: turn the map to match
            ax.invert_yaxis()
            ax.set_title(ax.get_title(), fontsize=9, family="monospace")
            ax.set_xlabel("grey = truth, blue = estimate\norange = hit, x = miss", fontsize=8)
            fig.tight_layout()
            fig.canvas.draw()
            panels[key] = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")
        view = Image.open(rec / r["file"])
        view = view.resize((round(view.width * HEIGHT / view.height), HEIGHT), Image.LANCZOS)
        im = Image.new("RGB", (view.width + panels[key].width, HEIGHT), "white")
        im.paste(view, (0, 0))
        im.paste(panels[key], (view.width, 0))
        frames.append(im)
        times.append(ms)

    # one palette for the whole GIF, so the colours do not flicker
    sheet = Image.new("RGB", (frames[0].width, HEIGHT * 4))
    for i in range(4):
        sheet.paste(frames[i * (len(frames) - 1) // 3], (0, i * HEIGHT))
    for i, c in enumerate(("#e8590c", "#2a7de1", "#d9d9d9")):  # give the map's few coloured pixels their own entries
        sheet.paste(c, (0, i * 60, 200, i * 60 + 60))
    pal = sheet.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    frames = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    out = ROOT / "docs" / f"search_and_{rows[-1]['stage']}.gif"
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=times, loop=0, optimize=True)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB, {len(frames)} frames, {sum(times) / 1000:.0f} s)")


if __name__ == "__main__":
    main()
