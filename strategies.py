"""Where to poke next: the blind serpentine sweep (thesis baseline) and a greedy active strategy.

Both strategies see only what the robot felt: a list of (x, y, height) poke results, where height is
the contact height above the table (0 for a bare-table poke). No ground truth goes in here.

Greedy idea, in one line: keep a Gaussian Process (GP) guess of the height map, and poke where it is
least sure whether there is an object.
  - A GP is like a stretchy sheet pinned at every measured point: between pins it gives a best guess
    (mean) and an error bar (sigma) that grows with distance from the nearest pin.
  - "Is there an object here?" = "is the height above OBJ_HEIGHT?". The straddle score
        score = 1.96 * sigma - |mean - OBJ_HEIGHT|
    is high where the error bar is wide AND the guess is near the yes/no line. So the robot first
    spreads out (everything is uncertain), and once it hits something it pokes around the object's
    edges, which is exactly where the shape is decided. (Level-set estimation, Gotovos et al. 2013.)
"""

import torch

OBJ_HEIGHT = 0.04      # [m] yes/no line for "object here": half the expected object height (tuned offline)
HIT_HEIGHT = 0.005     # [m] a touch that stops this far above the table felt an object. Table touches read < 1.1 mm;
                       # a tip scraping down a side wall can stop at any height, so half the object height is too strict
LENGTH_SCALE = 0.02    # [m] how far one poke "informs" its neighbours in the GP (tuned offline)
SIGNAL_STD = 0.05      # [m] expected spread of heights (objects are ~5-10 cm tall)
NOISE_STD = 0.003      # [m] measurement noise of a poke height
TRAVEL_WEIGHT = 0.05   # score penalty per metre of travel, breaks ties towards nearby pokes


def serpentine(lo, hi, spacing):
    """Row-by-row sweep over the rectangle lo..hi (x, y), like the thesis scan."""
    xs = torch.arange(lo[0], hi[0] + 1e-6, spacing).tolist()
    ys = torch.arange(lo[1], hi[1] + 1e-6, spacing).tolist()
    return [(x, y) for i, x in enumerate(xs) for y in (ys if i % 2 == 0 else ys[::-1])]


class HeightGP:
    """GP regression of table-relative height over a grid of candidate (x, y) cells."""

    def __init__(self, lo, hi, cell=0.01, device="cpu"):
        xs = torch.arange(lo[0], hi[0] + 1e-6, cell, device=device)
        ys = torch.arange(lo[1], hi[1] + 1e-6, cell, device=device)
        gx, gy = torch.meshgrid(xs, ys, indexing="ij")
        self.grid_shape = gx.shape
        self.cells = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
        self.X = torch.empty(0, 2, device=device)
        self.y = torch.empty(0, device=device)
        self.mean = torch.zeros(len(self.cells), device=device)
        self.std = torch.full((len(self.cells),), SIGNAL_STD, device=device)

    @staticmethod
    def _k(a, b):
        return SIGNAL_STD**2 * torch.exp(-torch.cdist(a, b) ** 2 / (2 * LENGTH_SCALE**2))

    def add(self, x, y, height):
        self.X = torch.cat([self.X, torch.tensor([[x, y]], device=self.X.device)])
        self.y = torch.cat([self.y, torch.tensor([height], device=self.y.device)])
        K = self._k(self.X, self.X) + NOISE_STD**2 * torch.eye(len(self.X), device=self.X.device)
        Ks = self._k(self.cells, self.X)
        L = torch.linalg.cholesky(K)
        self.mean = Ks @ torch.cholesky_solve(self.y.unsqueeze(-1), L).squeeze(-1)
        v = torch.cholesky_solve(Ks.T, L)
        self.std = (SIGNAL_STD**2 - (Ks * v.T).sum(-1)).clamp_min(1e-12).sqrt()

    def next_poke(self, here_xy, spread=True):
        if spread and not bool((self.y > OBJ_HEIGHT).any()):
            # Nothing found yet: every cell is equally unsure, so the straddle score would only pick the
            # nearest cell and the search would crawl like a sweep. Instead poke as far as possible from
            # every poke so far (farthest-point sampling): the table gets covered evenly and fast.
            gap = torch.cdist(self.cells, self.X).min(1).values if len(self.X) else \
                (self.cells - torch.tensor(here_xy, device=self.cells.device)).norm(dim=-1)
            i = int(torch.argmax(gap))
            return tuple(self.cells[i].tolist()), float(gap[i])
        score = 1.96 * self.std - (self.mean - OBJ_HEIGHT).abs()
        score = score - TRAVEL_WEIGHT * (self.cells - torch.tensor(here_xy, device=self.cells.device)).norm(dim=-1)
        i = int(torch.argmax(score))
        return tuple(self.cells[i].tolist()), float(score[i])

    def footprint(self):
        """Cells the GP currently believes are object (the estimated shape seen from above)."""
        return self.mean > OBJ_HEIGHT

    def iou(self, true_mask):
        pred = self.footprint()
        inter = (pred & true_mask).sum().item()
        union = (pred | true_mask).sum().item()
        return inter / union if union else 1.0


# Edge detection from force direction. Measured in sim (logs/explore_greedy_test.csv): flat-top contacts
# already tilt 10-17 deg (friction drag, biased towards -x), real edge contacts often tilt LESS than that
# (the tip centre is rarely in the 0-1 cm band past the edge where the sphere rides the corner), and
# two flat contacts tilted 36-37 deg. So the signal is buried in noise for now: off by default in explore.py.
EDGE_TILT_DEG = 30.0   # contact force tilted more than this from vertical = the tip landed on an edge
EDGE_PAD = 0.005       # [m] pseudo-samples placed this far inside / outside a detected edge
NO_INFO_MARGIN = 0.01  # [m] box side grows this far past the last hit when no miss bounds it yet


def edge_direction(normal):
    """Flat surfaces (table, object top) push straight up. A clearly tilted contact force means the
    tip sphere is resting on an edge, and its horizontal part points away from the object.
    Returns that outward (x, y) unit vector, or None for a flat contact."""
    n = torch.as_tensor(normal, dtype=torch.float32).cpu()
    horiz = n[:2].norm()
    tilt = torch.rad2deg(torch.atan2(horiz, n[2].abs()))
    if tilt < EDGE_TILT_DEG:
        return None
    return (n[:2] / horiz).tolist()


class BoxEstimate:
    """Sharp shape estimate: an axis-aligned box fitted to what the robot felt.

    Why: the GP is a smooth model, so it turns the cube's sharp edge into a ramp and the estimated shape
    spills ~1-2 cm past the real edge. Here we assume the object is a box (true for this scene):
      - every hit (contact above HIT_HEIGHT) is inside the box,
      - every miss is outside, and the tip sphere clears a disk of tip_radius around it,
      - an edge contact (tilted force) pins one side exactly where it touched.
    Each side sits at a pinned edge if there is one, otherwise halfway between the outermost hit and
    the nearest miss beyond it."""

    def __init__(self, tip_radius):
        self.r = tip_radius
        self.hits, self.misses, self.edges = [], [], []  # edges: (x, y, outward_x, outward_y)

    def add(self, x, y, height, normal=None):
        (self.hits if height > HIT_HEIGHT else self.misses).append((x, y))
        d = edge_direction(normal) if (normal is not None and height > HIT_HEIGHT) else None
        if d is not None:
            self.edges.append((x, y, d[0], d[1]))
        return d

    def bounds(self):
        """((x_lo, x_hi), (y_lo, y_hi)) or None before the first hit."""
        if not self.hits:
            return None
        H = torch.tensor(self.hits)
        M = torch.tensor(self.misses) if self.misses else torch.empty(0, 2)
        out = []
        for ax in (0, 1):
            o = 1 - ax
            # misses that can bound this axis: those beside the object, not past its corners
            near = M[(M[:, o] >= H[:, o].min() - self.r) & (M[:, o] <= H[:, o].max() + self.r)]
            lo_h, hi_h = H[:, ax].min().item(), H[:, ax].max().item()
            below, above = near[near[:, ax] < lo_h][:, ax], near[near[:, ax] > hi_h][:, ax]
            lo = (lo_h + below.max().item() + self.r) / 2 if len(below) else lo_h - NO_INFO_MARGIN
            hi = (hi_h + above.min().item() - self.r) / 2 if len(above) else hi_h + NO_INFO_MARGIN
            # edge contacts facing along this axis override the guess
            lo_pins = [e[ax] for e in self.edges if e[2 + ax] < -0.7]
            hi_pins = [e[ax] for e in self.edges if e[2 + ax] > 0.7]
            if lo_pins:
                lo = sorted(lo_pins)[len(lo_pins) // 2]
            if hi_pins:
                hi = sorted(hi_pins)[len(hi_pins) // 2]
            out.append((min(lo, lo_h), max(hi, hi_h)))
        return out

    def footprint(self, cells):
        b = self.bounds()
        if b is None:
            return torch.zeros(len(cells), dtype=torch.bool, device=cells.device)
        (x0, x1), (y0, y1) = b
        return (cells[:, 0] >= x0) & (cells[:, 0] <= x1) & (cells[:, 1] >= y0) & (cells[:, 1] <= y1)


MAX_OBJ = 0.10  # [m] widest object we expect: 8 cm cube + a tip radius of graze on each side (prior)


class MultiBoxEstimate:
    """Several objects: group the hits into objects, then fit one BoxEstimate per group.

    Two groups join when some hit of one and some hit of the other have no miss on the straight line
    between them (a miss there means table, so a gap) and the joined hits still fit in a MAX_OBJ square.
    The line test can never wrongly cut one cube (a segment inside a box stays inside it), so a single
    cube stays whole as long as no touch on it is misread as table (see HIT_HEIGHT); the size cap stops a chain of hits from swallowing
    neighbouring cubes. Two separate objects with no poke between them yet can still look like one;
    the greedy GP sees that gap as uncertain and pokes it, which splits them."""

    def __init__(self, tip_radius):
        self.r = tip_radius
        self.hits, self.misses = [], []

    def add(self, x, y, height, normal=None):
        (self.hits if height > HIT_HEIGHT else self.misses).append((x, y))

    def _clear(self, a, b, M):
        """No miss within one tip radius of segment a-b."""
        if not len(M):
            return True
        ab = b - a
        t = ((M - a) @ ab / ab.dot(ab).clamp_min(1e-12)).clamp(0, 1)
        gap = (M - (a + t[:, None] * ab)).norm(dim=-1)
        return not bool((gap < self.r).any())

    def groups(self):
        """List of hit index lists, one per object. Closest pairs join first."""
        n = len(self.hits)
        if n == 0:
            return []
        H = torch.tensor(self.hits)
        M = torch.tensor(self.misses) if self.misses else torch.empty(0, 2)
        parent = list(range(n))
        lo, hi = H.clone(), H.clone()  # per-root hit bounding box

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        D = torch.cdist(H, H)
        iu = torch.triu_indices(n, n, 1)
        for k in D[iu[0], iu[1]].argsort().tolist():
            i, j = iu[0, k].item(), iu[1, k].item()
            ri, rj = root(i), root(j)
            if ri == rj:
                continue
            nlo, nhi = torch.minimum(lo[ri], lo[rj]), torch.maximum(hi[ri], hi[rj])
            if bool(((nhi - nlo) > MAX_OBJ).any()) or not self._clear(H[i], H[j], M):
                continue
            parent[ri] = rj
            lo[rj], hi[rj] = nlo, nhi
        out = {}
        for i in range(n):
            out.setdefault(root(i), []).append(i)
        return list(out.values())

    def boxes(self):
        """One BoxEstimate per object (sharing all misses)."""
        res = []
        for g in self.groups():
            b = BoxEstimate(self.r)
            b.hits = [self.hits[i] for i in g]
            b.misses = list(self.misses)
            res.append(b)
        return res

    def footprint(self, cells):
        fp = torch.zeros(len(cells), dtype=torch.bool, device=cells.device)
        for b in self.boxes():
            fp |= b.footprint(cells)
        return fp
