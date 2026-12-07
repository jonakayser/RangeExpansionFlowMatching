"""Whole-trajectory ("kymograph") flow matching: the entire future in one sample.

Instead of predicting one ring after another, the model generates the complete future
as an image over time (rows) and angle (columns), the colony's kymograph, in a single
flow from noise. This is the ring analogue of video generation: all future frames are
denoised jointly, so they stay consistent with each other and errors cannot pile up step
by step.

Sample layout, for a start step t0, ``frames`` future frames ``dt`` steps apart:

* target ``x1`` (2, F, N): for frame j = 1..F, 2 f_j - 1 and g_j / G - 1 with
  g_j = (r_j - r_{j-1}) / dt the growth per step over interval j. The radius is rebuilt by
  summing growth from r_0, so it can never shrink. Frames after the last simulated step
  are masked out of the loss (and flagged in the condition).
* condition (2 + 2H + 4, F, N), constant along time unless noted:
  - 2 f_0 - 1 and (r_0 - mean r_0) / S: the start ring
  - g / G - 1 for the H intervals of ``dt`` steps before t0 (the fitness signal)
  - 2 f - 1 at the H earlier frames t0 - h dt (how sector edges moved)
  - share of treated steps in interval j (varies along time)
  - steps since treatment onset at the start of interval j, / 100 (varies along time)
  - frame valid flag and j / F (vary along time)
* globals (3): mean r_0 / 2000, t0 / 160, dt / 8, fed with flow time through FiLM.

The network is a 2D U-Net over (time, angle): circular padding along angle, zero
padding along time, stride-2 downsampling of both, FiLM conditioning in every block.

Optional attention (each behind its own config flag, all off by default, so the plain
U-Net and its checkpoints are unchanged):

* ``t_attn``: temporal attention in every U-Net level, for each angle bin along the time
  axis, so late frames can read early frames at full angular resolution. Rotary position
  encoding on the frames' step offsets from t0; pre-norm with adaLN modulation from the
  flow-time embedding and a zero-initialised gate on the residual. With ``t_attn_history``
  the history rings join as extra keys and values at their (negative) step offsets.
* ``t_attn_window``: each bin also attends to the +-w neighbouring bins over time.
* ``a_attn_levels``: axial attention across angle in the coarsest levels, with rotary
  encoding at whole-number frequencies around the ring, so rotation symmetry is kept.
* ``hist_film``: control without attention: history features pooled over the ring are
  added to the FiLM embedding (colony-wide fitness inference only).

New modules are created after all existing ones and start as the identity, so with the
same seed every variant starts from exactly the plain U-Net's function.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.format import RingTrajectory
from .data import Encoding, treatment_plan_of
from .flow import EMA, resolve_device, sample_flow_time
from .model import time_embedding


@dataclass
class KymoConfig:
    n_bins: int = 128
    frames: int = 16  # future frames per sample
    dt: int = 8  # steps between frames
    history: int = 3  # past intervals (and frames) in the condition
    t_max: float = 160.0  # last simulated step; later frames are masked
    width: int = 32
    mults: tuple = (1, 2, 2, 4)
    kernel_t: int = 3
    kernel_a: int = 5
    emb_dim: int = 128
    batch_size: int = 32
    steps: int = 3000
    lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup: int = 200
    ema: float = 0.999
    t_sampling: str = "logit_normal"
    cond_noise: float = 0.02
    seed: int = 0
    log_every: int = 100
    eval_every: int = 500
    threads: int = 4
    device: str = "auto"
    # attention options (all off by default: the plain U-Net)
    t_attn: bool = False  # temporal attention per angle bin in every level
    t_attn_history: bool = True  # history rings as extra keys/values (with t_attn)
    t_attn_window: int = 0  # also attend to +-w neighbouring bins (with t_attn)
    a_attn_levels: int = 0  # axial attention across angle in the coarsest n levels
    hist_film: bool = False  # control: ring-pooled history features into the FiLM embedding
    attn_head_dim: int = 16

    @property
    def cond_channels(self) -> int:
        return 2 + 2 * self.history + 4


# ------------------------------------------------------------------ encoding
def _plan_features(plan: np.ndarray, t0: int, dt: int, frames: int, t_max: float):
    """Per future interval: treated share, steps since onset at its start / 100, valid flag, position."""
    share, tau, valid, pos = [], [], [], []
    on = np.flatnonzero(plan > 0)
    onset = int(on[0]) if on.size else None
    for j in range(1, frames + 1):
        a, b = t0 + (j - 1) * dt, t0 + j * dt
        seg = plan[min(a, len(plan) - 1): min(b, len(plan))]
        share.append(float(seg.mean()) if seg.size else float(plan[-1]))
        tau.append(0.0 if onset is None or a < onset else (a - onset) / 100.0)
        valid.append(1.0 if b <= t_max + 1e-9 else 0.0)
        pos.append(j / frames)
    return np.asarray(share), np.asarray(tau), np.asarray(valid), np.asarray(pos)


def encode_condition(cfg: KymoConfig, enc: Encoding, f_hist: np.ndarray, r_hist: np.ndarray, plan: np.ndarray,
                     t0: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Condition (C, F, N), globals (3,), valid mask (F,).

    ``f_hist``, ``r_hist``: (H + 1, N) rings at t0, t0 - dt, ..., t0 - H dt (most recent first).
    """
    H, Fr, N = cfg.history, cfg.frames, f_hist.shape[-1]
    f0, r0 = f_hist[0], r_hist[0]
    chans = [2 * f0 - 1, (r0 - r0.mean()) / enc.shape_scale]
    chans += [(r_hist[h] - r_hist[h + 1]) / cfg.dt / enc.growth_scale - 1 for h in range(H)]
    chans += [2 * f_hist[h + 1] - 1 for h in range(H)]
    ring = np.repeat(np.stack(chans)[:, None, :], Fr, axis=1)
    share, tau, valid, pos = _plan_features(plan, int(t0), cfg.dt, Fr, cfg.t_max)
    per_frame = np.stack([share, tau, valid, pos])[:, :, None].repeat(N, axis=2)
    cond = np.concatenate([ring, per_frame]).astype(np.float32)
    glob = np.array([r0.mean() / enc.radius_scale, t0 / 160.0, cfg.dt / enc.dt_scale], np.float32)
    return cond, glob, valid.astype(np.float32)


class KymoDataset:
    """All start frames of trajectories with regular frame spacing (rings pooled to cfg.n_bins)."""

    def __init__(self, trajectories: Sequence[RingTrajectory], cfg: KymoConfig, enc: Encoding | None = None):
        self.trs, self.cfg, self.enc = list(trajectories), cfg, enc or Encoding()
        self.plans = [treatment_plan_of(t) for t in self.trs]
        self.index = []
        for i, tr in enumerate(self.trs):
            spacing = float(tr.time[1] - tr.time[0])
            self.step = int(round(cfg.dt / spacing))
            if abs(self.step * spacing - cfg.dt) > 1e-6:
                raise ValueError(f"dt {cfg.dt} is not a multiple of the frame spacing {spacing}")
            for k in range(cfg.history * self.step, tr.n_frames - self.step):
                self.index.append((i, k))
        self.index = np.asarray(self.index, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.index)

    def item(self, j: int, rng: np.random.Generator | None = None):
        i, k = self.index[j]
        tr, cfg, s = self.trs[i], self.cfg, self.step
        f = np.nan_to_num(tr.fraction, nan=0.0)
        hist = [k - h * s for h in range(cfg.history + 1)]
        cond, glob, valid = encode_condition(cfg, self.enc, f[hist], tr.radius[hist], self.plans[i], int(tr.time[k]))
        x1 = np.zeros((2, cfg.frames, tr.n_bins), np.float32)
        for jj in range(1, cfg.frames + 1):
            kk = k + jj * s
            if valid[jj - 1] and kk < tr.n_frames:
                x1[0, jj - 1] = 2 * f[kk] - 1
                x1[1, jj - 1] = (tr.radius[kk] - tr.radius[kk - s]) / cfg.dt / self.enc.growth_scale - 1
            else:
                valid[jj - 1] = 0.0
        cond[-2] = valid[:, None]  # keep the flag consistent with the data actually available
        if rng is not None:
            shift = int(rng.integers(tr.n_bins))
            cond, x1 = np.roll(cond, shift, -1), np.roll(x1, shift, -1)
            if rng.random() < 0.5:
                cond, x1 = cond[..., ::-1].copy(), x1[..., ::-1].copy()
        return cond, x1, glob, valid

    def batch(self, idx, rng=None):
        return tuple(np.stack(z) for z in zip(*[self.item(j, rng) for j in idx]))


# ------------------------------------------------------------------- network
class CircConv2d(nn.Conv2d):
    """Conv over (time, angle): circular padding along angle, zero padding along time."""

    def __init__(self, cin, cout, k=(3, 5), stride=(1, 1)):
        super().__init__(cin, cout, k, stride=stride, padding=0)

    def forward(self, x):
        (kt, ka), (st, sa) = self.kernel_size, self.stride
        pa, pt = ka - sa, kt - st
        x = F.pad(x, (pa // 2, pa - pa // 2, 0, 0), mode="circular")
        x = F.pad(x, (0, 0, pt // 2, pt - pt // 2))
        return super().forward(x)


class ResBlock2d(nn.Module):
    def __init__(self, cin, cout, emb_dim, k):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(8, cin), cin)
        self.conv1 = CircConv2d(cin, cout, k)
        self.norm2 = nn.GroupNorm(min(8, cout), cout)
        self.conv2 = CircConv2d(cout, cout, k)
        self.film = nn.Linear(emb_dim, 2 * cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.film(emb)[:, :, None, None].chunk(2, dim=1)
        h = self.conv2(F.silu(self.norm2(h) * (1 + scale) + shift))
        return h + self.skip(x)


# ----------------------------------------------------------------- attention
def _rope(x: torch.Tensor, ang: torch.Tensor) -> torch.Tensor:
    """Rotary encoding: rotate consecutive pairs of the last dimension of ``x`` by ``ang`` (..., L, d/2).

    Done as one complex multiplication, several times faster on CPU than the real form."""
    xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2).contiguous())
    rot = torch.polar(torch.ones_like(ang, dtype=torch.float32), ang.float())
    return torch.view_as_real(xc * rot).flatten(-2).to(x.dtype)


def time_freqs(head_dim: int) -> torch.Tensor:
    """Rotary frequencies along time, in radians per step: wavelengths from 4 to 1,024 steps."""
    n = head_dim // 2
    wavelength = 4.0 * 256.0 ** (torch.arange(n, dtype=torch.float32) / max(1, n - 1))
    return 2 * math.pi / wavelength


class AdaNorm(nn.Module):
    """Pre-norm with scale, shift and residual gate from the (flow time + globals) embedding, all zero at init."""

    def __init__(self, ch: int, emb_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(ch, elementwise_affine=False)
        self.mod = nn.Linear(emb_dim, 3 * ch)
        nn.init.zeros_(self.mod.weight)
        nn.init.zeros_(self.mod.bias)

    def forward(self, x: torch.Tensor, emb: torch.Tensor):
        """``x`` (B, ..., C) -> modulated norm(x) and gate, both broadcastable to ``x``."""
        shape = (x.shape[0],) + (1,) * (x.dim() - 2) + (x.shape[-1],)
        scale, shift, gate = (z.reshape(shape) for z in self.mod(emb).chunk(3, dim=-1))
        return self.norm(x) * (1 + scale) + shift, gate


class TimeAttention(nn.Module):
    """Attention along time, separately for every angle bin (optionally also over +-``window`` neighbours).

    Queries are the frames at this level; keys and values are the same frames plus, if given,
    history tokens. Positions are step offsets from t0, encoded with rotary embeddings, so
    only the time difference between two frames matters.
    """

    def __init__(self, ch: int, emb_dim: int, head_dim: int = 16, window: int = 0, hist_dim: int = 0):
        super().__init__()
        self.heads = max(1, ch // head_dim)
        self.hd = ch // self.heads
        if self.hd % 2:
            raise ValueError("attention head size must be even")
        self.ada = AdaNorm(ch, emb_dim)
        self.qkv = nn.Linear(ch, 3 * ch)
        self.proj = nn.Linear(ch, ch)
        self.window = int(window)
        if self.window:
            self.angle_bias = nn.Parameter(torch.zeros(self.heads, 2 * self.window + 1))
        if hist_dim:
            self.hnorm = nn.LayerNorm(hist_dim)
            self.hkv = nn.Linear(hist_dim, 2 * ch)
        self.register_buffer("freqs", time_freqs(self.hd), persistent=False)

    def forward(self, h, emb, pos, hist=None, hpos=None):
        """``h`` (B, C, T, N); ``pos`` (T,) steps; ``hist`` (B, Hn, N, D) tokens at ``hpos`` (Hn,) steps."""
        B, C, T, N = h.shape
        xn, gate = self.ada(h.permute(0, 3, 2, 1), emb)  # B, N, T, C
        q, k, v = self.qkv(xn).reshape(B, N, T, 3, self.heads, self.hd).permute(3, 0, 1, 4, 2, 5)  # B, N, heads, T, hd
        ang = pos.to(h.dtype)[:, None] * self.freqs
        q, k = _rope(q, ang), _rope(k, ang)
        if hist is not None:
            hk, hv = self.hkv(self.hnorm(hist)).reshape(B, -1, N, 2, self.heads, self.hd).permute(3, 0, 2, 4, 1, 5)
            hk = _rope(hk, hpos.to(h.dtype)[:, None] * self.freqs)
            k, v = torch.cat([k, hk], dim=3), torch.cat([v, hv], dim=3)
        if self.window:
            # keys and values of the +-w neighbouring bins (circular). The learned bias per angular
            # offset enters through two extra dimensions (query 1, key bias), so the fused attention
            # kernel can be used instead of an explicit mask; values get zeros there.
            w, S = self.window, k.shape[3]
            pad = k.new_zeros(B, N, self.heads, S, 2)
            k, v = torch.cat([k, pad], dim=-1), torch.cat([v, pad], dim=-1)
            q = torch.cat([q, F.pad(torch.ones_like(q[..., :1]), (0, 1))], dim=-1)

            def neighbours(z):  # (B, N, heads, S, d) -> (B, N, heads, 2w + 1, S, d)
                zp = torch.cat([z[:, -w:], z, z[:, :w]], dim=1)
                return torch.stack([zp[:, o:o + N] for o in range(2 * w + 1)], dim=3)

            kb = F.pad(self.angle_bias[:, :, None, None] * self.hd ** 0.5, (self.hd, 1))  # heads, 2w + 1, 1, hd + 2
            k, v = (neighbours(k) + kb).flatten(3, 4), neighbours(v).flatten(3, 4)
        d = q.shape[-1]
        out = F.scaled_dot_product_attention(q.reshape(B * N, self.heads, T, d), k.reshape(B * N, self.heads, -1, d),
                                             v.reshape(B * N, self.heads, -1, d), scale=self.hd ** -0.5)
        out = out[..., :self.hd].reshape(B, N, self.heads, T, self.hd).transpose(2, 3).reshape(B, N, T, C)
        return h + (gate * self.proj(out)).permute(0, 3, 2, 1)


class AngleAttention(nn.Module):
    """Attention across all angle bins of each time row; rotary encoding at whole-number frequencies
    around the ring, so it depends only on the angular distance and wraps around."""

    def __init__(self, ch: int, emb_dim: int, head_dim: int = 16):
        super().__init__()
        self.heads = max(1, ch // head_dim)
        self.hd = ch // self.heads
        if self.hd % 2:
            raise ValueError("attention head size must be even")
        self.ada = AdaNorm(ch, emb_dim)
        self.qkv = nn.Linear(ch, 3 * ch)
        self.proj = nn.Linear(ch, ch)
        self.register_buffer("harmonics", torch.arange(1, self.hd // 2 + 1, dtype=torch.float32), persistent=False)

    def forward(self, h, emb):
        B, C, T, N = h.shape
        xn, gate = self.ada(h.permute(0, 2, 3, 1), emb)  # B, T, N, C
        q, k, v = self.qkv(xn).reshape(B, T, N, 3, self.heads, self.hd).permute(3, 0, 1, 4, 2, 5)  # B, T, heads, N, hd
        ang = (2 * math.pi / N) * torch.arange(N, device=h.device, dtype=h.dtype)[:, None] * self.harmonics
        q, k = _rope(q, ang), _rope(k, ang)
        out = F.scaled_dot_product_attention(*(z.reshape(B * T, self.heads, N, self.hd) for z in (q, k, v)))
        out = out.reshape(B, T, self.heads, N, self.hd).transpose(2, 3).reshape(B, T, N, C)
        return h + (gate * self.proj(out)).permute(0, 3, 1, 2)


class HistoryTokens(nn.Module):
    """The history rings at t0 - h dt (h = 0..H) as attention tokens per angle bin.

    Features per ring and bin: 2 f - 1, the growth into that ring (none for the oldest), the
    front shape (current ring only) and two flags; read from the condition channels, then
    a circular convolution over angle mixes neighbouring bins.
    """

    def __init__(self, history: int, dim: int = 32, k: int = 5):
        super().__init__()
        self.history, self.k = history, k
        self.conv1 = nn.Conv1d(5, dim, k)
        self.conv2 = nn.Conv1d(dim, dim, 1)

    def features(self, cond: torch.Tensor) -> torch.Tensor:
        c, H = cond[:, :, 0, :], self.history  # ring channels are constant along time
        zero = torch.zeros_like(c[:, 0])
        rows = []
        for h in range(H + 1):
            f = c[:, 0] if h == 0 else c[:, 2 + H + h - 1]
            g = c[:, 2 + h] if h < H else zero
            shape = c[:, 1] if h == 0 else zero
            rows.append(torch.stack([f, g, shape, zero + float(h == 0), zero + float(h < H)], dim=1))
        return torch.stack(rows, dim=1)  # B, H + 1, 5, N

    def forward(self, cond: torch.Tensor) -> torch.Tensor:
        x = self.features(cond)
        B, Hn, _, N = x.shape
        x = x.flatten(0, 1)
        p = self.k - 1
        x = self.conv2(F.silu(self.conv1(F.pad(x, (p // 2, p - p // 2), mode="circular"))))
        return x.reshape(B, Hn, -1, N).transpose(2, 3)  # B, H + 1, N, dim


class HistoryPool(nn.Module):
    """Control: per-bin history features averaged over the ring, added to the FiLM embedding (zero at init)."""

    def __init__(self, cin: int, emb_dim: int, hidden: int = 64):
        super().__init__()
        self.cin = cin
        self.net = nn.Sequential(nn.Conv1d(cin, hidden, 1), nn.SiLU(), nn.Conv1d(hidden, hidden, 1), nn.SiLU())
        self.out = nn.Linear(hidden, emb_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, cond: torch.Tensor) -> torch.Tensor:
        return self.out(self.net(cond[:, :self.cin, 0, :]).mean(-1))


class KymoUNet(nn.Module):
    """v(x_t, t | cond, globals): (B, 2, F, N) -> (B, 2, F, N)."""

    def __init__(self, cond_ch: int, glob_dim: int = 3, width: int = 32, mults=(1, 2, 2, 4), emb_dim: int = 128,
                 k=(3, 5), *, frames: int = 16, history: int = 3, dt: int = 8, t_attn: bool = False,
                 t_attn_history: bool = True, t_attn_window: int = 0, a_attn_levels: int = 0, hist_film: bool = False,
                 attn_head_dim: int = 16):
        super().__init__()
        self.emb_dim = emb_dim
        self.emb = nn.Sequential(nn.Linear(emb_dim + glob_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.inp = CircConv2d(2 + cond_ch, width, k)
        chans = [width * m for m in mults]
        self.down, self.pool, self.up, self.upsample = nn.ModuleList(), nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        c, skips = width, []
        for i, ch in enumerate(chans):
            self.down.append(nn.ModuleList([ResBlock2d(c, ch, emb_dim, k), ResBlock2d(ch, ch, emb_dim, k)]))
            skips.append(ch)
            c = ch
            if i < len(chans) - 1:
                self.pool.append(CircConv2d(c, c, (4, 4), stride=(2, 2)))
        self.mid = nn.ModuleList([ResBlock2d(c, c, emb_dim, k), ResBlock2d(c, c, emb_dim, k)])
        for i, ch in reversed(list(enumerate(chans))):
            self.up.append(nn.ModuleList([ResBlock2d(c + skips[i], ch, emb_dim, k), ResBlock2d(ch, ch, emb_dim, k)]))
            c = ch
            if i > 0:
                self.upsample.append(nn.Upsample(scale_factor=2, mode="nearest"))
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), CircConv2d(c, 2, k))
        self.levels = len(chans)
        # optional attention: created after the plain U-Net, so its initialisation is unchanged
        self.history, self.dt = history, dt
        self.hist_tokens = self.t_attn = self.a_attn = self.hist_pool = None
        if t_attn:
            # only levels with at least 4 time rows: with 2 rows one convolution already sees every frame
            t_levels = [i for i in range(self.levels) if frames >> i >= 4]
            hist_dim = 32 if t_attn_history else 0
            if hist_dim:
                self.hist_tokens = HistoryTokens(history, hist_dim, k[1])
            self.t_attn = nn.ModuleDict()
            for i in t_levels:
                self.t_attn[f"down{i}"] = TimeAttention(chans[i], emb_dim, attn_head_dim, t_attn_window, hist_dim)
            if self.levels - 1 in t_levels:
                self.t_attn["mid"] = TimeAttention(chans[-1], emb_dim, attn_head_dim, t_attn_window, hist_dim)
            for i in t_levels:
                self.t_attn[f"up{i}"] = TimeAttention(chans[i], emb_dim, attn_head_dim, t_attn_window, hist_dim)
        if a_attn_levels:
            if not 0 < a_attn_levels <= self.levels:
                raise ValueError(f"a_attn_levels must be between 1 and {self.levels}")
            self.a_attn = nn.ModuleDict()
            for i in range(self.levels - a_attn_levels, self.levels):
                self.a_attn[f"down{i}"] = AngleAttention(chans[i], emb_dim, attn_head_dim)
            self.a_attn["mid"] = AngleAttention(chans[-1], emb_dim, attn_head_dim)
            for i in range(self.levels - a_attn_levels, self.levels):
                self.a_attn[f"up{i}"] = AngleAttention(chans[i], emb_dim, attn_head_dim)
        if hist_film:
            self.hist_pool = HistoryPool(2 + 2 * history, emb_dim)

    def _attend(self, name: str, level: int, h, emb, ctx):
        if self.t_attn is not None and name in self.t_attn:
            pos, hist, hpos = ctx
            hist_l = None
            if hist is not None:
                B, Hn, N, D = hist.shape
                hist_l = hist.reshape(B, Hn, h.shape[-1], N // h.shape[-1], D).mean(3)
            h = self.t_attn[name](h, emb, pos[level], hist_l, hpos)
        if self.a_attn is not None and name in self.a_attn:
            h = self.a_attn[name](h, emb)
        return h

    def forward(self, x, t, cond, glob, frame_steps: torch.Tensor | None = None):
        """``frame_steps`` (F,): steps from t0 to each future frame, for the temporal attention
        (default ``dt`` * 1..F). Ignored by the plain U-Net."""
        emb = self.emb(torch.cat([time_embedding(t, self.emb_dim), glob], dim=1))
        if self.hist_pool is not None:
            emb = emb + self.hist_pool(cond)
        ctx = None
        if self.t_attn is not None:
            Fr = x.shape[2]
            if frame_steps is None:
                frame_steps = self.dt * torch.arange(1, Fr + 1, device=x.device, dtype=x.dtype)
            pos = [frame_steps.reshape(Fr >> i, 1 << i).mean(1) for i in range(self.levels)]  # merged frames: mean
            hist = self.hist_tokens(cond) if self.hist_tokens is not None else None
            hpos = -self.dt * torch.arange(self.history + 1, device=x.device, dtype=x.dtype)
            ctx = (pos, hist, hpos)
        h = self.inp(torch.cat([x, cond], dim=1))
        skips = []
        for i, (b1, b2) in enumerate(self.down):
            h = b2(b1(h, emb), emb)
            if ctx is not None or self.a_attn is not None:
                h = self._attend(f"down{i}", i, h, emb, ctx)
            skips.append(h)
            if i < self.levels - 1:
                h = self.pool[i](h)
        h = self.mid[0](h, emb)
        if ctx is not None or self.a_attn is not None:
            h = self._attend("mid", self.levels - 1, h, emb, ctx)
        h = self.mid[1](h, emb)
        for j, (b1, b2) in enumerate(self.up):
            h = b2(b1(torch.cat([h, skips.pop()], dim=1), emb), emb)
            if ctx is not None or self.a_attn is not None:
                h = self._attend(f"up{self.levels - 1 - j}", self.levels - 1 - j, h, emb, ctx)
            if j < self.levels - 1:
                h = self.upsample[j](h)
        return self.out(h)


def build_kymo(cfg: KymoConfig) -> KymoUNet:
    if cfg.frames % 2 ** (len(cfg.mults) - 1) or cfg.n_bins % 2 ** (len(cfg.mults) - 1):
        raise ValueError("frames and n_bins must be divisible by 2^(levels - 1)")
    return KymoUNet(cfg.cond_channels, width=cfg.width, mults=tuple(cfg.mults), emb_dim=cfg.emb_dim,
                    k=(cfg.kernel_t, cfg.kernel_a), frames=cfg.frames, history=cfg.history, dt=cfg.dt,
                    t_attn=cfg.t_attn,
                    t_attn_history=cfg.t_attn_history, t_attn_window=cfg.t_attn_window,
                    a_attn_levels=cfg.a_attn_levels, hist_film=cfg.hist_film, attn_head_dim=cfg.attn_head_dim)


def masked_cfm_loss(model, cond, x1, glob, mask, t_mode="logit_normal", gen=None):
    x0 = torch.randn(x1.shape, generator=gen, device=x1.device)
    t = sample_flow_time(x1.shape[0], t_mode, gen, x1.device)
    xt = (1 - t)[:, None, None, None] * x0 + t[:, None, None, None] * x1
    err = (model(xt, t, cond, glob) - (x1 - x0)) ** 2
    w = mask[:, None, :, None].expand_as(err)
    return (err * w).sum() / w.sum().clamp_min(1.0)


@torch.no_grad()
def masked_cfm_loss_chunked(model, cond, x1, glob, mask, t_mode="logit_normal", gen=None, chunk: int = 32):
    """``masked_cfm_loss`` evaluated ``chunk`` windows at a time, for large validation batches on a GPU.

    Noise and flow times are drawn for the whole batch first, in the same order, so the result
    equals the unchunked loss up to floating-point summation order.
    """
    x0 = torch.randn(x1.shape, generator=gen, device=x1.device)
    t = sample_flow_time(x1.shape[0], t_mode, gen, x1.device)
    num = torch.zeros((), device=x1.device)
    den = torch.zeros((), device=x1.device)
    for i in range(0, x1.shape[0], chunk):
        s = slice(i, i + chunk)
        tt = t[s][:, None, None, None]
        xt = (1 - tt) * x0[s] + tt * x1[s]
        err = (model(xt, t[s], cond[s], glob[s]) - (x1[s] - x0[s])) ** 2
        w = mask[s][:, None, :, None].expand_as(err)
        num += (err * w).sum()
        den += w.sum()
    return num / den.clamp_min(1.0)


# ------------------------------------------------------------------- training
def train_kymo(train_trajs, valid_trajs, cfg: KymoConfig, out_dir, log: Callable[[str], None] = print) -> dict:
    """Same conventions as refm.ml.flow.train: best EMA weights in model.pt, config.json, history.json."""
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(cfg.threads)
    device = resolve_device(cfg.device)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ds_train = KymoDataset([t.pool(cfg.n_bins) for t in train_trajs], cfg)
    ds_valid = KymoDataset([t.pool(cfg.n_bins) for t in valid_trajs], cfg)
    rng = np.random.default_rng(cfg.seed)
    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    model = build_kymo(cfg).to(device)
    log(f"kymo model: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters; {len(ds_train)} train / "
        f"{len(ds_valid)} valid windows of {cfg.frames} frames x {cfg.dt} steps; device {device}")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / cfg.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / cfg.steps))))
    ema = EMA(model, cfg.ema)
    vidx = np.random.default_rng(1).choice(len(ds_valid), size=min(256, len(ds_valid)), replace=False)
    vb = [torch.from_numpy(a).to(device) for a in ds_valid.batch(vidx)]
    history = {"step": [], "loss": [], "valid_step": [], "valid_loss": [], "best_step": None, "best_valid_loss": None,
               "seconds": None}
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    t0, running = time.time(), []
    for step in range(1, cfg.steps + 1):
        cond, x1, glob, mask = (torch.from_numpy(a).to(device, non_blocking=True)
                                for a in ds_train.batch(rng.integers(len(ds_train), size=cfg.batch_size), rng))
        if cfg.cond_noise > 0:
            cond = cond + cfg.cond_noise * torch.randn(cond.shape, generator=gen, device=device)
        loss = masked_cfm_loss(model, cond, x1, glob, mask, cfg.t_sampling, gen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        ema.update(model)
        running.append(loss.item())
        if step % cfg.log_every == 0:
            history["step"].append(step)
            history["loss"].append(float(np.mean(running)))
            log(f"step {step}: loss {np.mean(running):.4f} ({time.time() - t0:.0f}s)")
            running = []
        if step % cfg.eval_every == 0 or step == cfg.steps:
            backup = {k: v.clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema.shadow)
            model.eval()
            with torch.no_grad():
                g2 = torch.Generator(device=device).manual_seed(123)
                vl = float(np.mean([masked_cfm_loss_chunked(model, *vb[:3], vb[3], cfg.t_sampling, g2).item()
                                    for _ in range(4)]))
            model.load_state_dict(backup)
            model.train()
            history["valid_step"].append(step)
            history["valid_loss"].append(vl)
            best = history["best_valid_loss"] is None or vl < history["best_valid_loss"]
            if best:
                history["best_step"], history["best_valid_loss"] = step, vl
                torch.save({k: v.detach().cpu() for k, v in ema.shadow.items()}, out / "model.pt")
            log(f"  valid loss (EMA weights) {vl:.4f}" + (" (best, saved)" if best else ""))
            history["seconds"] = round(time.time() - t0, 1)
            (out / "history.json").write_text(json.dumps(history))
    return history


def load_kymo(model_dir, device: str = "cpu") -> tuple[KymoUNet, KymoConfig]:
    model_dir = Path(model_dir)
    d = json.loads((model_dir / "config.json").read_text())
    cfg = KymoConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})
    model = build_kymo(cfg)
    model.load_state_dict(torch.load(model_dir / "model.pt", weights_only=True, map_location="cpu"))
    model.to(resolve_device(device)).eval()
    return model, cfg


# ------------------------------------------------------------------- sampling
@torch.no_grad()
def sample_kymo(model, cfg: KymoConfig, history: RingTrajectory, t0: float, plan: np.ndarray, members: int, *,
                n_steps: int = 20, seed: int = 0, snap: float = 0.02, enc: Encoding | None = None,
                return_path: bool = False):
    """``members`` futures of the colony whose rings (at ``cfg.n_bins``) up to ``t0`` are in ``history``.

    With ``return_path`` the raw states along the flow are returned as well:
    ``(futures, path)`` with ``path`` of shape (n_steps + 1, members, 2, frames, N), from the
    noise at flow time 0 to the sample at flow time 1 (for visualising the denoising).
    """
    enc = enc or Encoding()
    dev = next(model.parameters()).device
    idx = []
    for h in range(cfg.history + 1):
        t = t0 - h * cfg.dt
        k = int(np.argmin(np.abs(history.time - t)))
        if abs(history.time[k] - t) > 1e-6:
            raise ValueError(f"history needs a ring at step {t}")
        idx.append(k)
    f_hist = np.nan_to_num(history.fraction[idx], nan=0.0)
    cond, glob, valid = encode_condition(cfg, enc, f_hist, history.radius[idx], plan, int(t0))
    cond_t = torch.from_numpy(cond)[None].expand(members, -1, -1, -1).to(dev)
    glob_t = torch.from_numpy(glob)[None].expand(members, -1).to(dev)
    gen = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((members, 2, cfg.frames, history.n_bins), generator=gen, device=dev)
    ts = torch.linspace(0, 1, n_steps + 1).tolist()
    path = [x.cpu().numpy()] if return_path else None
    for i in range(n_steps):
        x = x + (ts[i + 1] - ts[i]) * model(x, torch.full((members,), ts[i], device=dev), cond_t, glob_t)
        if return_path:
            path.append(x.cpu().numpy())
    x = x.cpu().numpy()
    f = np.clip((x[:, 0] + 1) / 2, 0, 1)
    if snap > 0:
        f = np.where(f < snap, 0.0, np.where(f > 1 - snap, 1.0, f))
    g = np.maximum((x[:, 1] + 1) * enc.growth_scale, 0.0)
    r0 = history.radius[idx[0]]
    r = r0[None, None] + np.cumsum(g * cfg.dt, axis=1)
    n_valid = int(valid.sum())
    times = t0 + cfg.dt * np.arange(n_valid + 1)
    out = []
    for m in range(members):
        fr = np.concatenate([f_hist[:1], f[m, :n_valid]])
        rr = np.concatenate([r0[None], r[m, :n_valid]])
        out.append(RingTrajectory(fraction=fr, radius=rr, time=times,
                                  treatment_on=plan[np.clip(times.astype(int), 0, len(plan) - 1)].astype(bool),
                                  meta={"source": "kymo_model", "member": m}))
    return (out, np.stack(path)) if return_path else out


__all__ = ["KymoConfig", "KymoDataset", "KymoUNet", "build_kymo", "load_kymo", "sample_kymo", "train_kymo"]
