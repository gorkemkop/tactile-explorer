"""PPO on the fast touch env.

Run (from tactile_explorer/):  python -m rl.train --iters 300
Watch:                         tensorboard --logdir rl/runs

Each iteration: every env plays one full episode (60 pokes, random 1-3 cubes), then PPO improves the
policy on that batch. Reward per poke = IoU gain, so an episode's return = its final shape IoU.
"""

import argparse
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from rl.policy import ActorCritic
from rl.touch_env import TouchEnv

p = argparse.ArgumentParser()
p.add_argument("--envs", type=int, default=256)
p.add_argument("--horizon", type=int, default=60)
p.add_argument("--iters", type=int, default=300)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--epochs", type=int, default=4)
p.add_argument("--minibatches", type=int, default=16)
p.add_argument("--gamma", type=float, default=0.99)
p.add_argument("--lam", type=float, default=0.95)
p.add_argument("--clip", type=float, default=0.2)
p.add_argument("--ent", type=float, default=0.005)
p.add_argument("--name", default="ppo")
args = p.parse_args()

dev = "cuda"
torch.backends.cudnn.benchmark = True
HERE = Path(__file__).parent
env = TouchEnv(args.envs, args.horizon, dev, seed=0)
net = ActorCritic().to(dev)
opt = torch.optim.Adam(net.parameters(), lr=args.lr)
writer = SummaryWriter(HERE / "runs" / args.name)
(HERE / "checkpoints").mkdir(exist_ok=True)
T, B = args.horizon, args.envs
amp = dict(device_type="cuda", dtype=torch.bfloat16)

obs_buf = torch.zeros(T, B, *env.obs().shape[1:], dtype=torch.bfloat16, device=dev)
mask_buf = torch.zeros(T, B, env.C, dtype=torch.bool, device=dev)
act_buf = torch.zeros(T, B, dtype=torch.long, device=dev)
logp_buf, val_buf, rew_buf = (torch.zeros(T, B, device=dev) for _ in range(3))

obs = env.obs()
best = 0.0
for it in range(args.iters):
    t0 = time.time()
    # ---- rollout: one full episode per env (all envs start and end together) ----
    finals = []
    net.eval()
    with torch.no_grad(), torch.autocast(**amp):
        for k in range(T):
            mask = env.action_mask()
            dist, v = net(obs, mask)
            a = dist.sample()
            obs_buf[k], mask_buf[k], act_buf[k] = obs, mask, a
            logp_buf[k], val_buf[k] = dist.log_prob(a), v
            obs, r, done, info = env.step(a)
            rew_buf[k] = r
            finals.append(info["final_iou"])
    # ---- advantages (GAE); the episode ends at T, so no bootstrap ----
    adv = torch.zeros_like(rew_buf)
    last = torch.zeros(B, device=dev)
    for k in reversed(range(T)):
        nv = val_buf[k + 1] if k + 1 < T else torch.zeros(B, device=dev)
        delta = rew_buf[k] + args.gamma * nv - val_buf[k]
        last = delta + args.gamma * args.lam * last
        adv[k] = last
    ret = adv + val_buf
    # ---- PPO update ----
    net.train()
    n = T * B
    flat = lambda x: x.reshape(n, *x.shape[2:])
    O, M, A, LP, AD, RT = map(flat, (obs_buf, mask_buf, act_buf, logp_buf, adv, ret))
    AD = (AD - AD.mean()) / (AD.std() + 1e-8)
    stats = []
    for _ in range(args.epochs):
        for idx in torch.randperm(n, device=dev).chunk(args.minibatches):
            with torch.autocast(**amp):
                dist, v = net(O[idx], M[idx])
            ratio = (dist.log_prob(A[idx]) - LP[idx]).exp()
            pg = -torch.min(ratio * AD[idx], ratio.clamp(1 - args.clip, 1 + args.clip) * AD[idx]).mean()
            vl = (v - RT[idx]).pow(2).mean()
            ent = dist.entropy().mean()
            loss = pg + 0.5 * vl - args.ent * ent
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            stats.append(torch.stack([pg.detach(), vl.detach(), ent.detach()]))
    pg_m, vl_m, ent_m = torch.stack(stats).mean(0).tolist()
    fin = torch.cat(finals).mean().item()
    writer.add_scalar("episode/final_iou", fin, it)
    writer.add_scalar("loss/policy", pg_m, it)
    writer.add_scalar("loss/value", vl_m, it)
    writer.add_scalar("policy/entropy", ent_m, it)
    if fin > best:
        best = fin
        torch.save(net.state_dict(), HERE / "checkpoints" / f"{args.name}_best.pt")
    torch.save(net.state_dict(), HERE / "checkpoints" / f"{args.name}_last.pt")
    print(f"[{it:4d}] final IoU {fin:.3f} (best {best:.3f}) | entropy {ent_m:.2f} | value loss {vl_m:.4f} | "
          f"{time.time() - t0:.1f} s/iter", flush=True)
