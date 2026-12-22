"""Score any poke-choosing policy on the fast env, on a fixed set of random tables (same seed = same tables).

Two scores per run:
  iou_env  - the env's own nearest-hit/nearest-miss estimate (what RL is trained on)
  iou_box  - strategies.MultiBoxEstimate, the box fit the arm sim reports (fair comparison with greedy)

Run:  python -m rl.evaluate            (from tactile_explorer/, greedy + random)
"""

import sys

import torch

from rl.touch_env import HI, LO, R, TouchEnv
from strategies import HeightGP, MultiBoxEstimate


def run(choose, num=128, horizon=60, seed=123, device="cuda"):
    """choose(env, step) -> (B,) cell indices. Returns dict of (B, horizon) IoU curves."""
    env = TouchEnv(num, horizon, device, seed)
    curves_env = []
    box_curves = torch.zeros(num, horizon)
    boxes = [MultiBoxEstimate(R) for _ in range(num)]
    truth = env.truth.clone()
    rects, active = env.rects.clone().cpu(), env.active.clone().cpu()
    n_cubes = active.sum(-1)
    touched = [set() for _ in range(num)]
    n_groups = torch.zeros(num, horizon, dtype=torch.long)
    n_touched = torch.zeros(num, horizon, dtype=torch.long)
    for k in range(horizon):
        a = choose(env, k)
        t = env.t.clone()
        b = torch.arange(num, device=device)
        hit, rec = env.poke(env.cells[a])  # same as inside step, to read the result before auto-reset
        _, _, _, _ = env.step(a) if k < horizon - 1 else (None, None, None, None)
        if k < horizon - 1:
            curves_env.append(env.iou.clone())
        for i in range(num):
            x, y = rec[i, 0].item(), rec[i, 1].item()
            boxes[i].add(x, y, 0.08 if hit[i] else 0.0)
            if hit[i]:  # which cube was touched (rec lies on its footprint)
                r = rects[i]
                inside = active[i] & (r[:, 0] - 1e-4 <= x) & (x <= r[:, 1] + 1e-4) & (r[:, 2] - 1e-4 <= y) & (y <= r[:, 3] + 1e-4)
                touched[i].update(inside.nonzero().flatten().tolist())
            n_groups[i, k] = len(boxes[i].groups())
            n_touched[i, k] = len(touched[i])
            fp = boxes[i].footprint(env.cells)
            box_curves[i, k] = ((fp & truth[i]).sum() / (fp | truth[i]).sum().clamp(min=1)).item()
    return {"box": box_curves, "n_cubes": n_cubes, "groups": n_groups, "touched": n_touched}


def greedy_chooser(spread=True):
    gps = {}

    def choose(env, k):
        out = torch.zeros(env.B, dtype=torch.long, device=env.dev)
        for i in range(env.B):
            if k == 0:
                gps[i] = HeightGP(LO, HI, cell=0.01, device=env.dev)
            else:  # feed the last poke result
                p, h = env.pts[i, k - 1], env.hit[i, k - 1]
                gps[i].add(p[0].item(), p[1].item(), 0.08 if h else 0.0)
            here = (LO[0], (LO[1] + HI[1]) / 2) if k == 0 else tuple(env.cells[gps[i].last].tolist())
            xy, _ = gps[i].next_poke(here, spread=spread)
            idx = env.cell_index(torch.tensor(xy, device=env.dev))
            gps[i].last = idx
            out[i] = idx
        return out
    return choose


def random_chooser(env, k):
    logits = torch.rand(env.B, env.C, device=env.dev).masked_fill(~env.action_mask(), -1e9)
    return logits.argmax(-1)


def rl_chooser(ckpt, greedy_pick=True):
    from rl.policy import ActorCritic
    net = ActorCritic().to("cuda")
    net.load_state_dict(torch.load(ckpt, map_location="cuda"))
    net.eval()

    @torch.no_grad()
    def choose(env, k):
        dist, _ = net(env.obs(), env.action_mask())
        return dist.probs.argmax(-1) if greedy_pick else dist.sample()
    return choose


def summary(name, res):
    c, n = res["box"], res["n_cubes"]
    line = f"{name:14s} IoU@20 {c[:, 19].mean():.2f} @40 {c[:, 39].mean():.2f} @60 {c[:, -1].mean():.2f} |"
    for k in (1, 2, 3):
        m = n == k
        line += f" {k} cube(s) @60 {c[m, -1].mean():.2f}"
    g, t = res["groups"], res["touched"]
    line += " | count ok"
    for k in (19, 39, 59):
        line += f" @{k + 1} {(g[:, k] == t[:, k]).float().mean():.2f}"
    line += f" | split {(g > t).float().mean():.2f} merge {(g < t).float().mean():.2f}"
    print(line)


if __name__ == "__main__":
    num = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    ckpt = sys.argv[2] if len(sys.argv) > 2 else "rl/checkpoints/ppo_v1_best.pt"
    short = "--short" in sys.argv  # greedy + RL argmax only
    if not short:
        summary("random", run(random_chooser, num))
    summary("greedy", run(greedy_chooser(True), num))
    summary("RL (argmax)", run(rl_chooser(ckpt, True), num))
    if not short:
        summary("RL (sample)", run(rl_chooser(ckpt, False), num))
