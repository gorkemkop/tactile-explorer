"""Actor-critic for "which cell to poke next".

Fully convolutional actor: the network looks at the belief map like an image and outputs one score
(logit) per cell; softmax over the cells = where to poke. Convolutions are the same everywhere on the
table, so what it learns about "an edge looks like this" works at any position, and the output keeps
the map's layout (unlike flattening into an MLP). Dilated convolutions widen the view (receptive field
~60 cells) so it can also reason about far, untouched parts of the table.
Critic: the same features pooled into one number, the expected remaining IoU gain.
"""

import torch
import torch.nn as nn

from rl.touch_env import N, OBS_CH


class ConvBlock(nn.Module):
    def __init__(self, ch, dil):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=dil, dilation=dil)

    def forward(self, x):
        return x + torch.relu(self.conv(x))  # residual: easy to stack


class ActorCritic(nn.Module):
    def __init__(self, ch=32):
        super().__init__()
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, N), torch.linspace(-1, 1, N), indexing="ij")
        self.register_buffer("coords", torch.stack([ys, xs])[None])  # where am I on the table
        self.stem = nn.Sequential(nn.Conv2d(OBS_CH + 2, ch, 3, padding=1), nn.ReLU())
        self.trunk = nn.Sequential(*[ConvBlock(ch, d) for d in (1, 2, 4, 8, 16, 1)])
        self.actor = nn.Conv2d(ch, 1, 1)
        self.critic = nn.Sequential(nn.Linear(2 * ch, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, obs, mask):
        coords = self.coords
        if obs.shape[-2:] != coords.shape[-2:]:  # another table area: stretch the coordinates over it
            coords = nn.functional.interpolate(coords, size=obs.shape[-2:], mode="bilinear", align_corners=True)
        x = torch.cat([obs.float(), coords.expand(len(obs), -1, -1, -1)], 1)
        f = self.trunk(self.stem(x))
        logits = self.actor(f).flatten(1).float().masked_fill(~mask, -1e9)  # no repeat pokes
        pooled = torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1)
        value = self.critic(pooled).squeeze(-1).float()
        return torch.distributions.Categorical(logits=logits), value
