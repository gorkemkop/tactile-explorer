"""Off-screen 3D recording of a run: renders the Newton scene to JPEG frames, without opening a window.

    rec = Recorder(bot, "logs/rec_demo")   # hooks into bot.on_step
    rec.touch(point, hit)                  # leaves a marker in the scene: orange = object, grey = table
    rec.stage = "clear"; rec.close()       # frames.csv lists every frame with its time, poke and stage

make_run_gif.py turns the folder into a GIF.
"""

import csv
import math
from pathlib import Path

import pyglet

pyglet.options["headless"] = True  # EGL: must be set before the viewer is imported

import numpy as np
import warp as wp
from isaaclab_newton.physics import NewtonManager
from newton.viewer import ViewerGL
from PIL import Image

EYE, TARGET = (1.75, 0.85, 1.25), (0.42, -0.02, 0.62)
SIZE = (720, 560)
EVERY = 40  # physics steps between frames (0.2 s)


class Recorder:
    def __init__(self, bot, folder):
        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=True)
        for old in self.dir.glob("f*.jpg"):
            old.unlink()
        self.viewer = ViewerGL(width=SIZE[0], height=SIZE[1], headless=True)
        self.viewer.set_model(NewtonManager.get_model())
        d = np.subtract(TARGET, EYE)
        self.viewer.set_camera(wp.vec3(*EYE), math.degrees(math.asin(d[2] / np.linalg.norm(d))),
                               math.degrees(math.atan2(d[1], d[0])))
        self.stage, self.poke, self.rows = "search", 0, []
        self.pts, self.cols = [], []
        bot.on_step.append(self._on_step)

    def touch(self, point, hit):
        self.poke += 1
        self.pts.append([float(v) for v in point])
        self.cols.append((0.91, 0.35, 0.05) if hit else (0.25, 0.25, 0.25))

    def _on_step(self, bot):
        if bot.steps % EVERY or not bot.tared:
            return
        v = self.viewer
        v.begin_frame(bot.steps * bot.dt)
        v.log_state(NewtonManager.get_state_0())
        if self.pts:
            n = len(self.pts)
            v.log_points("touches", wp.array(self.pts, dtype=wp.vec3), wp.array([0.007] * n, dtype=wp.float32),
                         wp.array(self.cols, dtype=wp.vec3),
                         hidden=self.stage != "search")  # the objects move now, their touch marks would float
        v.end_frame()
        name = f"f{len(self.rows):05d}.jpg"
        Image.fromarray(v.get_frame().numpy()).save(self.dir / name, quality=92)
        self.rows.append({"file": name, "t": round(bot.steps * bot.dt, 2), "poke": self.poke, "stage": self.stage})

    def close(self):
        with open(self.dir / "frames.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["file", "t", "poke", "stage"])
            w.writeheader()
            w.writerows(self.rows)
        print(f"[REC] {len(self.rows)} frames -> {self.dir}")
