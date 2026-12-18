"""Live plot of the gravity-compensated wrist force, in its own window next to the simulator."""

import csv

import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt  # noqa: E402


class ForcePlot:
    def __init__(self, threshold, window_s=10.0, redraw_every=20):
        self.t, self.fx, self.fy, self.fz, self.fn = [], [], [], [], []
        self.events = []  # (time, label) markers, e.g. contacts
        self.window_s, self.redraw_every, self.n = window_s, redraw_every, 0

        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(8, 4))
        self.fig.canvas.manager.set_window_title("Wrist F/T (gravity compensated)")
        (self.l_fx,) = self.ax.plot([], [], lw=1, label="Fx")
        (self.l_fy,) = self.ax.plot([], [], lw=1, label="Fy")
        (self.l_fz,) = self.ax.plot([], [], lw=1, label="Fz")
        (self.l_fn,) = self.ax.plot([], [], lw=2, color="black", label="|F|")
        self.ax.axhline(threshold, color="red", ls="--", lw=1, label=f"threshold {threshold} N")
        self.ax.set_xlabel("sim time [s]")
        self.ax.set_ylabel("force, world frame [N]")
        self.ax.legend(loc="upper left", ncol=5, fontsize=8)
        self.ax.grid(alpha=0.3)
        self.fig.tight_layout()

    def add(self, t, f_world):
        fx, fy, fz = (float(v) for v in f_world)
        self.t.append(t)
        self.fx.append(fx)
        self.fy.append(fy)
        self.fz.append(fz)
        self.fn.append((fx * fx + fy * fy + fz * fz) ** 0.5)
        self.n += 1
        if self.n % self.redraw_every == 0:
            self._redraw()

    def mark(self, t, label):
        self.events.append((t, label))
        self.ax.axvline(t, color="gray", lw=0.8)
        self.ax.text(t, self.ax.get_ylim()[1] * 0.9, f" {label}", fontsize=8, color="gray")

    def _redraw(self):
        t0 = max(0.0, self.t[-1] - self.window_s)
        for line, ys in ((self.l_fx, self.fx), (self.l_fy, self.fy), (self.l_fz, self.fz), (self.l_fn, self.fn)):
            line.set_data(self.t, ys)
        self.ax.set_xlim(t0, max(self.t[-1], t0 + 1.0))
        visible = [v for tt, *vals in zip(self.t, self.fx, self.fy, self.fz, self.fn) if tt >= t0 for v in vals]
        lo, hi = min(visible + [-1.0]), max(visible + [3.0])
        self.ax.set_ylim(lo - 0.5, hi + 0.5)
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def save(self, png_path, csv_path):
        """Save the full run (not just the visible window) as a PNG and a CSV."""
        self.ax.set_xlim(0, self.t[-1])
        self.ax.set_ylim(min(self.fx + self.fy + self.fz + [-1.0]) - 0.5, max(self.fn + [3.0]) + 0.5)
        self.fig.savefig(png_path, dpi=120)
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "fx", "fy", "fz", "f_norm"])
            w.writerows(zip(self.t, self.fx, self.fy, self.fz, self.fn))
