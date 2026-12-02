"""Velocity network: a 1D U-Net with circular convolutions and FiLM conditioning.

Circular padding makes the network equivariant to rotations of the colony
(circular shifts of the ring); reflections are learned through augmentation.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding of flow time t in [0, 1], shape (B, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(1000.0) * torch.arange(half, device=t.device) / half)
    args = t[:, None] * freqs[None] * 1000.0
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


class CircConv(nn.Conv1d):
    def __init__(self, cin, cout, k=5, stride=1):
        super().__init__(cin, cout, k, stride=stride, padding=0)

    def forward(self, x):
        if self.stride[0] == 1:
            p = (self.kernel_size[0] - 1) // 2
            x = F.pad(x, (p, self.kernel_size[0] - 1 - p), mode="circular")
        else:
            k, s = self.kernel_size[0], self.stride[0]
            x = F.pad(x, ((k - s) // 2, (k - s) - (k - s) // 2), mode="circular")
        return super().forward(x)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, emb_dim, k=5, groups=8):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, cin), cin)
        self.conv1 = CircConv(cin, cout, k)
        self.norm2 = nn.GroupNorm(min(groups, cout), cout)
        self.conv2 = CircConv(cout, cout, k)
        self.film = nn.Linear(emb_dim, 2 * cout)
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.film(emb).unsqueeze(-1).chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        h = self.conv2(F.silu(h))
        return h + self.skip(x)


class RingUNet(nn.Module):
    """v(x_t, t | cond, globals): (B, 2, N) -> (B, 2, N)."""

    def __init__(self, x_ch=2, cond_ch=3, glob_dim=5, width=64, mults=(1, 2, 2, 4), emb_dim=128, k=5):
        super().__init__()
        self.emb = nn.Sequential(nn.Linear(emb_dim + glob_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.emb_dim = emb_dim
        self.inp = CircConv(x_ch + cond_ch, width, k)
        chans = [width * m for m in mults]
        self.down, self.pool = nn.ModuleList(), nn.ModuleList()
        c = width
        skips = []
        for i, ch in enumerate(chans):
            self.down.append(nn.ModuleList([ResBlock(c, ch, emb_dim, k), ResBlock(ch, ch, emb_dim, k)]))
            skips.append(ch)
            c = ch
            if i < len(chans) - 1:
                self.pool.append(CircConv(c, c, 4, stride=2))
        self.mid = nn.ModuleList([ResBlock(c, c, emb_dim, k), ResBlock(c, c, emb_dim, k)])
        self.up, self.upsample = nn.ModuleList(), nn.ModuleList()
        for i, ch in reversed(list(enumerate(chans))):
            self.up.append(nn.ModuleList([ResBlock(c + skips[i], ch, emb_dim, k), ResBlock(ch, ch, emb_dim, k)]))
            c = ch
            if i > 0:
                self.upsample.append(nn.Upsample(scale_factor=2, mode="nearest"))
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), CircConv(c, x_ch, k))
        self.levels = len(chans)

    def forward(self, x, t, cond, glob):
        emb = self.emb(torch.cat([time_embedding(t, self.emb_dim), glob], dim=1))
        h = self.inp(torch.cat([x, cond], dim=1))
        skips = []
        for i, (b1, b2) in enumerate(self.down):
            h = b2(b1(h, emb), emb)
            skips.append(h)
            if i < self.levels - 1:
                h = self.pool[i](h)
        for b in self.mid:
            h = b(h, emb)
        for j, (b1, b2) in enumerate(self.up):
            h = torch.cat([h, skips.pop()], dim=1)
            h = b2(b1(h, emb), emb)
            if j < self.levels - 1:
                h = self.upsample[j](h)
        return self.out(h)
