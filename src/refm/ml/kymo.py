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


class KymoUNet(nn.Module):
    """v(x_t, t | cond, globals): (B, 2, F, N) -> (B, 2, F, N)."""

    def __init__(self, cond_ch: int, glob_dim: int = 3, width: int = 32, mults=(1, 2, 2, 4), emb_dim: int = 128,
                 k=(3, 5)):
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
            h = b2(b1(torch.cat([h, skips.pop()], dim=1), emb), emb)
            if j < self.levels - 1:
                h = self.upsample[j](h)
        return self.out(h)


def build_kymo(cfg: KymoConfig) -> KymoUNet:
    if cfg.frames % 2 ** (len(cfg.mults) - 1) or cfg.n_bins % 2 ** (len(cfg.mults) - 1):
        raise ValueError("frames and n_bins must be divisible by 2^(levels - 1)")
    return KymoUNet(cfg.cond_channels, width=cfg.width, mults=tuple(cfg.mults), emb_dim=cfg.emb_dim,
                    k=(cfg.kernel_t, cfg.kernel_a))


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
