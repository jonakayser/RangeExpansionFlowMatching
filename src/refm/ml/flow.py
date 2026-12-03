"""Conditional flow matching: training, sampling and autoregressive rollouts."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch

from ..data.format import RingTrajectory
from .data import Encoding, PairDataset, interval_treatment
from ..rings.project import project_sectors
from .model import RingUNet


@dataclass
class TrainConfig:
    n_bins: int = 512
    strides: tuple = (1, 2, 4)
    width: int = 64
    mults: tuple = (1, 2, 2, 4)
    batch_size: int = 32
    steps: int = 3000
    lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup: int = 200
    ema: float = 0.999
    t_sampling: str = "logit_normal"  # or "uniform"
    cond_noise: float = 0.0  # Gaussian noise on the conditioning state (robustness to rollout errors)
    seed: int = 0
    log_every: int = 100
    eval_every: int = 500
    threads: int = 4
    device: str = "auto"  # "auto" (CUDA if available), "cuda", "cpu"
    history: int = 1  # past growth intervals in the condition
    history_dt: int = 0  # steps per interval; 0 = the data's frame spacing (2 steps)


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def sample_flow_time(n: int, mode: str, gen: torch.Generator | None, device=None) -> torch.Tensor:
    if mode == "uniform":
        return torch.rand(n, generator=gen, device=device)
    if mode == "logit_normal":  # SD3: focus on intermediate noise levels
        return torch.sigmoid(torch.randn(n, generator=gen, device=device))
    raise ValueError(mode)


def cfm_loss(model, cond, x1, glob, t_mode="logit_normal", gen=None):
    """Straight-line flow matching: x_t = (1-t) x0 + t x1, target velocity x1 - x0."""
    x0 = torch.randn(x1.shape, generator=gen, device=x1.device)
    t = sample_flow_time(x1.shape[0], t_mode, gen, x1.device)
    xt = (1 - t)[:, None, None] * x0 + t[:, None, None] * x1
    v = model(xt, t, cond, glob)
    return torch.mean((v - (x1 - x0)) ** 2)


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                self.shadow[k].copy_(v)


def build_model(cfg: TrainConfig) -> RingUNet:
    return RingUNet(cond_ch=2 + cfg.history, width=cfg.width, mults=tuple(cfg.mults))


def train(train_trajs: Sequence[RingTrajectory], valid_trajs: Sequence[RingTrajectory], cfg: TrainConfig,
          out_dir: str | Path, log: Callable[[str], None] = print) -> dict:
    """Train a velocity model; writes ``model.pt``, ``config.json`` and ``history.json``.

    ``model.pt`` holds the EMA weights with the lowest validation loss so far (checked every
    ``eval_every`` steps). ``config.json`` is written at the start and ``history.json`` at every
    evaluation, so a run stopped early leaves a loadable model.
    """
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(cfg.threads)
    device = resolve_device(cfg.device)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    enc = Encoding()
    pooled = lambda trs: [tr.pool(cfg.n_bins) for tr in trs]  # noqa: E731
    ds_train = PairDataset(pooled(train_trajs), cfg.strides, enc, cfg.history, cfg.history_dt)
    ds_valid = PairDataset(pooled(valid_trajs), cfg.strides, enc, cfg.history, cfg.history_dt)
    rng = np.random.default_rng(cfg.seed)
    gen = torch.Generator(device=device).manual_seed(cfg.seed)

    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"model: {n_params / 1e6:.2f}M parameters; {len(ds_train)} train / {len(ds_valid)} valid pairs; device {device}")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / cfg.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / cfg.steps))))
    ema = EMA(model, cfg.ema)

    valid_idx = np.random.default_rng(1).choice(len(ds_valid), size=min(512, len(ds_valid)), replace=False)
    vcond, vx1, vglob = (torch.from_numpy(a).to(device) for a in ds_valid.batch(valid_idx))
    history = {"step": [], "loss": [], "valid_step": [], "valid_loss": [], "best_step": None, "best_valid_loss": None}
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    t0, running = time.time(), []
    for step in range(1, cfg.steps + 1):
        idx = rng.integers(len(ds_train), size=cfg.batch_size)
        cond, x1, glob = (torch.from_numpy(a).to(device, non_blocking=True) for a in ds_train.batch(idx, rng))
        if cfg.cond_noise > 0:
            cond = cond + cfg.cond_noise * torch.randn(cond.shape, generator=gen, device=device)
        loss = cfm_loss(model, cond, x1, glob, cfg.t_sampling, gen)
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
            vl = evaluate_loss(model, ema, vcond, vx1, vglob, cfg.t_sampling)
            history["valid_step"].append(step)
            history["valid_loss"].append(vl)
            best = history["best_valid_loss"] is None or vl < history["best_valid_loss"]
            if best:
                history["best_step"], history["best_valid_loss"] = step, vl
                torch.save({k: v.detach().cpu() for k, v in ema.shadow.items()}, out / "model.pt")
            log(f"  valid loss (EMA weights) {vl:.4f}" + (" (best, saved)" if best else
                                                          f" (best {history['best_valid_loss']:.4f} at step {history['best_step']})"))
            (out / "history.json").write_text(json.dumps(history))
    return history


@torch.no_grad()
def evaluate_loss(model, ema, cond, x1, glob, t_mode, repeats=4):
    backup = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(ema.shadow)
    model.eval()
    gen = torch.Generator(device=cond.device).manual_seed(123)
    losses = [cfm_loss(model, cond, x1, glob, t_mode, gen).item() for _ in range(repeats)]
    model.load_state_dict(backup)
    model.train()
    return float(np.mean(losses))


def load_model(model_dir: str | Path, device: str = "cpu") -> tuple[RingUNet, TrainConfig]:
    model_dir = Path(model_dir)
    cfg_dict = json.loads((model_dir / "config.json").read_text())
    cfg = TrainConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg_dict.items()})
    model = build_model(cfg)
    model.load_state_dict(torch.load(model_dir / "model.pt", weights_only=True, map_location="cpu"))
    model.to(resolve_device(device))
    model.eval()
    return model, cfg


# ---------------------------------------------------------------- sampling
@torch.no_grad()
def sample(model, cond, glob, n_steps=20, gen=None) -> torch.Tensor:
    """Integrate dx/dt = v(x, t) from noise (t=0) to data (t=1) with Euler steps."""
    x = torch.randn((cond.shape[0], 2, cond.shape[-1]), generator=gen, device=cond.device)
    ts = torch.linspace(0, 1, n_steps + 1).tolist()
    for i in range(n_steps):
        t = torch.full((x.shape[0],), float(ts[i]), device=x.device)
        x = x + (ts[i + 1] - ts[i]) * model(x, t, cond, glob)
    return x


@torch.no_grad()
def rollout_ensemble(model, f0: np.ndarray, r0: np.ndarray, g0: np.ndarray, t0: float, plan: np.ndarray,
                     t_end: float, dt: int, members: int, *, enc: Encoding | None = None, n_steps: int = 20,
                     seed: int = 0, snap: float = 0.02, project: float | None = None) -> list[RingTrajectory]:
    """Sample ``members`` futures of one ring from time ``t0`` to ``t_end`` in steps of ``dt``.

    ``f0, r0`` are the ring at ``t0`` (N bins, the model's resolution) and ``g0`` the
    growth per step over the preceding interval, shape (N,), or over the K preceding
    intervals, shape (K, N), most recent first, for a model trained with ``history`` K > 1
    (then ``dt`` must equal its ``history_dt``). ``plan`` is the per-step treatment plan.
    ``project``: after every step, project the resistant fraction onto sector structure
    (:func:`refm.rings.project.project_sectors` with this isolated-bin threshold); None
    (default) keeps the raw model output. Projection removes fractional noise from a
    poorly trained model but biases sectors to widen (edge bins above 0.5 round up),
    which made post-treatment takeover too fast with the trained model.
    """
    enc = enc or Encoding()
    dev = next(model.parameters()).device
    gen = torch.Generator(device=dev).manual_seed(seed)
    M, N = members, f0.shape[-1]
    f = np.repeat(np.asarray(f0, np.float32)[None], M, 0)
    r = np.repeat(np.asarray(r0, np.float32)[None], M, 0)
    g = np.repeat(np.asarray(g0, np.float32)[None], M, 0)
    multi = g.ndim == 3  # (M, K, N): keep a sliding window of past growth
    t = float(t0)
    frames_f, frames_r, times, treat = [f.copy()], [r.copy()], [t], [bool(plan[min(int(t), len(plan) - 1)])]
    while t + dt <= t_end + 1e-9:
        share, now, tau = interval_treatment(plan, int(t), int(dt))
        cond = torch.from_numpy(enc.encode_state(f, r, g)).to(dev)
        glob = torch.from_numpy(np.stack([enc.encode_globals(dt, share, now, tau, float(r[m].mean()))
                                          for m in range(M)]))
        x = sample(model, cond, glob.to(dev), n_steps, gen).cpu().numpy()
        f, r_new, g_new = enc.decode_target(x, r, dt, snap)
        g = np.concatenate([g_new[:, None], g[:, :-1]], axis=1) if multi else g_new
        if project is not None:
            f = project_sectors(f, isolated=project)
        r = r_new.astype(np.float32)
        f = f.astype(np.float32)
        t += dt
        frames_f.append(f.copy())
        frames_r.append(r.copy())
        times.append(t)
        treat.append(bool(plan[min(int(t), len(plan) - 1)]))
    F_, R_ = np.stack(frames_f, 1), np.stack(frames_r, 1)
    out = []
    for m in range(M):
        out.append(RingTrajectory(fraction=F_[m], radius=R_[m], time=np.asarray(times), treatment_on=np.asarray(treat),
                                  meta={"source": "flow_model", "member": m, "treatment_plan": plan.tolist(),
                                        "dt": dt, "n_steps": n_steps, "project": project}))
    return out


__all__ = ["TrainConfig", "cfm_loss", "load_model", "rollout_ensemble", "sample", "train"]
