"""Fast, batched "where to touch next" environment for RL (pure torch, runs thousands of tables at once).

Why not train on the real arm sim: one poke there is ~6 s of physics, RL needs millions of pokes.
The decision RL has to learn is only *where* to poke, so this env models just that, using the same
contact rules the arm sim showed:
  - the probe tip is a sphere of radius R; a poke hits a cube if the tip comes within R of its top
    footprint, and the hit is recorded where the sphere touches it (on the edge for an edge contact),
  - a miss means bare table under the tip.

Same grid as the arm sim's 3-cube setup (explore.py --cubes): 1 cm cells over x 0.60..1.00, y -0.15..0.25,
41 x 41 = 1681 cells, cell index = ix * 41 + iy (like strategies.HeightGP).

Shape estimate (for reward and observation): a cell is "object" when its nearest hit is closer than its
nearest miss disk. Reward per poke = gain in footprint IoU of that estimate (sum over an episode = final IoU).
"""

import torch

LO, HI, CELL = (0.60, -0.15), (1.00, 0.25), 0.01
N = 41
R = 0.01             # probe tip radius [m]
CUBE = 0.08          # cube side [m]
MIN_GAP = 0.02       # min free space between cubes [m]
MAX_CUBES = 3
GAP_NORM = 0.20      # [m] distance-to-nearest-poke channel is divided by this and clipped to 1
OBS_CH = 5           # hits, misses, estimate, gap, time left


def grid_shape(lo, hi):
    return round((hi[0] - lo[0]) / CELL) + 1, round((hi[1] - lo[1]) / CELL) + 1


def make_cells(device, lo=LO, hi=HI):
    nx, ny = grid_shape(lo, hi)
    xs = lo[0] + CELL * torch.arange(nx, device=device)
    ys = lo[1] + CELL * torch.arange(ny, device=device)
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    return torch.stack([gx.reshape(-1), gy.reshape(-1)], -1)  # (nx * ny, 2)


class TouchEnv:
    def __init__(self, num_envs, horizon=60, device="cuda", seed=0, lo=LO, hi=HI, max_cubes=MAX_CUBES):
        self.B, self.T, self.dev = num_envs, horizon, device
        self.lo, self.hi, self.max_cubes = lo, hi, max_cubes  # other areas than the training one are allowed
        self.nx, self.ny = grid_shape(lo, hi)
        self.g = torch.Generator(device=device).manual_seed(seed)
        self.cells = make_cells(device, lo, hi)
        self.C = len(self.cells)
        self.reset_all()

    # ---------- episode setup ----------
    def _sample_cubes(self, n):
        """Random 1-3 non-overlapping 8 cm cubes, fully inside the area. Returns rects (n,3,4) x0 x1 y0 y1, active (n,3)."""
        h = CUBE / 2
        k = torch.randint(1, self.max_cubes + 1, (n,), generator=self.g, device=self.dev)
        centers = torch.zeros(n, MAX_CUBES, 2, device=self.dev)
        lo = torch.tensor([self.lo[0] + h, self.lo[1] + h], device=self.dev)
        span = torch.tensor([self.hi[0] - self.lo[0] - CUBE, self.hi[1] - self.lo[1] - CUBE], device=self.dev)
        for j in range(MAX_CUBES):
            ok = torch.zeros(n, dtype=torch.bool, device=self.dev)
            for _ in range(50):  # rejection sampling, vectorised over envs
                cand = lo + span * torch.rand(n, 2, generator=self.g, device=self.dev)
                clear = torch.ones(n, dtype=torch.bool, device=self.dev)
                for i in range(j):
                    d = (cand - centers[:, i]).abs()
                    clear &= (d > CUBE + MIN_GAP).any(-1)
                take = clear & ~ok
                centers[take, j] = cand[take]
                ok |= clear
                if ok.all():
                    break
        active = torch.arange(MAX_CUBES, device=self.dev)[None] < k[:, None]
        rects = torch.cat([centers[..., :1] - h, centers[..., :1] + h, centers[..., 1:] - h, centers[..., 1:] + h], -1)
        return rects, active

    def _truth(self, rects, active):
        x, y = self.cells[:, 0][None, None], self.cells[:, 1][None, None]
        inside = (x >= rects[..., 0:1] - 1e-6) & (x <= rects[..., 1:2] + 1e-6) & \
                 (y >= rects[..., 2:3] - 1e-6) & (y <= rects[..., 3:4] + 1e-6)
        return (inside & active[..., None]).any(1)  # (n, C)

    def reset_all(self):
        idx = torch.arange(self.B, device=self.dev)
        self.rects = torch.zeros(self.B, MAX_CUBES, 4, device=self.dev)
        self.active = torch.zeros(self.B, MAX_CUBES, dtype=torch.bool, device=self.dev)
        self.truth = torch.zeros(self.B, self.C, dtype=torch.bool, device=self.dev)
        self.pts = torch.zeros(self.B, self.T, 2, device=self.dev)
        self.hit = torch.zeros(self.B, self.T, dtype=torch.bool, device=self.dev)
        self.used = torch.zeros(self.B, self.T, dtype=torch.bool, device=self.dev)
        self.visited = torch.zeros(self.B, self.C, dtype=torch.bool, device=self.dev)
        self.t = torch.zeros(self.B, dtype=torch.long, device=self.dev)
        self.iou = torch.zeros(self.B, device=self.dev)
        self._reset(idx)

    def _reset(self, idx):
        if len(idx) == 0:
            return
        self.rects[idx], self.active[idx] = self._sample_cubes(len(idx))
        self.truth[idx] = self._truth(self.rects[idx], self.active[idx])
        self.pts[idx] = 0
        self.hit[idx] = False
        self.used[idx] = False
        self.visited[idx] = False
        self.t[idx] = 0
        self.iou[idx] = 0

    # ---------- belief ----------
    def estimate(self, gap_out=False):
        """Footprint estimate (B, C): nearest hit closer than nearest miss disk."""
        d = torch.cdist(self.cells[None].expand(self.B, -1, -1), self.pts)  # (B, C, T)
        inf = torch.tensor(1e3, device=self.dev)
        dh = torch.where((self.used & self.hit)[:, None], d, inf).min(-1).values
        dm = torch.where((self.used & ~self.hit)[:, None], d - R, inf).min(-1).values
        est = dh < dm
        if gap_out:
            gap = torch.where(self.used[:, None], d, inf).min(-1).values
            return est, gap
        return est

    def obs(self):
        est, gap = self.estimate(gap_out=True)
        hits = torch.zeros(self.B, self.C, device=self.dev)
        miss = torch.zeros(self.B, self.C, device=self.dev)
        cell_of = self.cell_index(self.pts)  # (B, T)
        hits.scatter_(1, cell_of, (self.used & self.hit).float())
        miss.scatter_(1, cell_of, (self.used & ~self.hit).float())
        tleft = (1 - self.t.float() / self.T)[:, None].expand(-1, self.C)
        o = torch.stack([hits, miss, est.float(), (gap / GAP_NORM).clamp(max=1), tleft], 1)
        return o.view(self.B, OBS_CH, self.nx, self.ny)

    def cell_index(self, xy):
        ix = ((xy[..., 0] - self.lo[0]) / CELL).round().long().clamp(0, self.nx - 1)
        iy = ((xy[..., 1] - self.lo[1]) / CELL).round().long().clamp(0, self.ny - 1)
        return ix * self.ny + iy

    # ---------- step ----------
    def poke(self, xy):
        """Contact model. xy (B,2) tip centre -> (hit (B,), recorded point (B,2))."""
        x, y = xy[:, None, 0], xy[:, None, 1]
        cx = torch.maximum(self.rects[..., 0], torch.minimum(x, self.rects[..., 1]))
        cy = torch.maximum(self.rects[..., 2], torch.minimum(y, self.rects[..., 3]))
        d = torch.hypot(x - cx, y - cy)
        d = torch.where(self.active, d, torch.full_like(d, 1e3))
        dmin, j = d.min(-1)
        hit = dmin < R
        b = torch.arange(self.B, device=self.dev)
        rec = torch.where(hit[:, None], torch.stack([cx[b, j], cy[b, j]], -1), xy)
        return hit, rec

    def step(self, action):
        """action (B,) cell index -> obs, reward, done, info. Auto-resets finished envs."""
        b = torch.arange(self.B, device=self.dev)
        xy = self.cells[action]
        hit, rec = self.poke(xy)
        self.pts[b, self.t] = rec
        self.hit[b, self.t] = hit
        self.used[b, self.t] = True
        self.visited[b, action] = True
        self.t += 1
        est = self.estimate()
        inter = (est & self.truth).sum(-1).float()
        union = (est | self.truth).sum(-1).float().clamp(min=1)
        iou = inter / union
        reward = iou - self.iou
        self.iou = iou
        done = self.t >= self.T
        info = {"final_iou": iou[done].clone(), "n_cubes": self.active[done].sum(-1)}
        self._reset(done.nonzero().squeeze(-1))
        return self.obs(), reward, done, info

    def action_mask(self):
        return ~self.visited
