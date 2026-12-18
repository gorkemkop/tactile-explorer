"""3D voxel belief map built only from touch.

Every voxel stores the log-odds  L = log(p / (1 - p))  that it is occupied:
    L = 0      -> p = 0.5, unknown (nothing observed yet)
    L < 0      -> probably free
    L > 0      -> probably occupied
Log-odds turn Bayes updates into additions, so each observation just adds a constant:
    probe passes through a voxel without force  -> add L_FREE (negative)
    probe feels a contact at a point            -> add L_OCC  (positive) to the voxel behind the surface
Values are clamped so a voxel can still change its mind later (e.g. if an object gets pushed).
"""

import torch

L_FREE = -0.4   # evidence per free observation (several passes needed to be confident)
L_OCC = 2.0     # evidence per contact (one firm contact is strong evidence)
L_CLAMP = 4.0   # |L| limit, i.e. p stays within ~[0.018, 0.982]


class BeliefMap:
    def __init__(self, lo, hi, voxel=0.01, device="cpu"):
        self.voxel = voxel
        self.device = device
        self.lo = torch.tensor(lo, dtype=torch.float32, device=device)
        hi = torch.tensor(hi, dtype=torch.float32, device=device)
        self.shape = tuple(int(round(v)) for v in ((hi - self.lo) / voxel).tolist())
        self.L = torch.zeros(self.shape, device=device)

        # Centre of every voxel, flattened to (N, 3), for distance queries.
        axes = [self.lo[i] + voxel * (torch.arange(n, device=device) + 0.5) for i, n in enumerate(self.shape)]
        gx, gy, gz = torch.meshgrid(*axes, indexing="ij")
        self.centers = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)

    # -- queries ----------------------------------------------------------------------------------
    def prob(self):
        return torch.sigmoid(self.L)

    def index_of(self, point):
        """Voxel index (ix, iy, iz) containing a world point, or None if outside the map."""
        idx = torch.floor((point - self.lo) / self.voxel).long()
        if (idx < 0).any() or any(int(idx[i]) >= self.shape[i] for i in range(3)):
            return None
        return tuple(int(v) for v in idx.tolist())

    # -- updates ----------------------------------------------------------------------------------
    def mark_free_segment(self, p0, p1, radius):
        """The probe occupied the space around segment p0-p1 without feeling force, so it is free.

        Only voxels whose centre is within `radius` of the segment are updated. Keep radius small
        (about half a voxel) so we never 'free' the voxel right at a surface we are touching."""
        d = p1 - p0
        t = ((self.centers - p0) @ d / d.dot(d).clamp_min(1e-12)).clamp(0.0, 1.0)
        closest = p0 + t.unsqueeze(-1) * d
        near = (self.centers - closest).norm(dim=-1) <= radius
        flat = self.L.view(-1)
        flat[near] = (flat[near] + L_FREE).clamp(-L_CLAMP, L_CLAMP)

    def mark_contact(self, point, normal):
        """A contact at `point` on a surface whose outward normal is `normal`.

        The object is on the far side of the surface, so we step half a voxel *into* it (against
        the normal) and mark that voxel occupied. Points outside the map (e.g. the table, which sits
        below the map's floor) are ignored: we already know where the table is."""
        idx = self.index_of(point - 0.5 * self.voxel * normal)
        if idx is not None:
            self.L[idx] = (self.L[idx] + L_OCC).clamp(-L_CLAMP, L_CLAMP)
        return idx

    # -- metrics ----------------------------------------------------------------------------------
    def stats(self, true_occupied=None):
        """Simple numbers to compare exploration strategies later (Phase 4)."""
        p = self.prob().view(-1)
        out = {
            "known_free_%": 100.0 * (p < 0.3).float().mean().item(),
            "occupied_voxels": int((p > 0.7).sum()),
            "unknown_%": 100.0 * ((p >= 0.3) & (p <= 0.7)).float().mean().item(),
        }
        if true_occupied is not None:
            hit = (p > 0.7) & true_occupied
            out["true_occupied_found"] = f"{int(hit.sum())}/{int(true_occupied.sum())}"
            out["false_occupied"] = int(((p > 0.7) & ~true_occupied).sum())
        return out

    def true_occupancy_box(self, center, size):
        """Ground truth for an axis-aligned box: which voxel centres lie inside it (evaluation only)."""
        c = torch.tensor(center, device=self.device)
        return ((self.centers - c).abs() <= size / 2).all(dim=-1)

    # -- visualisation ------------------------------------------------------------------------------
    def log_rerun(self, rr, path="belief"):
        """Draw the map into the Rerun 3D view: occupied voxels as red boxes, free ones as faint dots."""
        p = self.prob().view(-1)
        occ = p > 0.6
        free = p < 0.45  # show "leaning free" too: one pass only reaches p = 0.40
        if occ.any():
            alpha = ((p[occ] - 0.5) * 2 * 255).clamp(80, 255).to(torch.uint8).cpu()
            colors = torch.stack([torch.full_like(alpha, 230), torch.full_like(alpha, 60),
                                  torch.full_like(alpha, 40), alpha], dim=-1)
            rr.log(f"{path}/occupied", rr.Boxes3D(centers=self.centers[occ].cpu().numpy(),
                                                  half_sizes=[[self.voxel / 2] * 3],
                                                  colors=colors.numpy(), fill_mode="solid"))
        else:
            rr.log(f"{path}/occupied", rr.Clear(recursive=False))
        if free.any():
            rr.log(f"{path}/free", rr.Points3D(self.centers[free].cpu().numpy(), radii=0.0015,
                                               colors=[[60, 200, 120, 120]]))
