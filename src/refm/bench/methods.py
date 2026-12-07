"""Methods under test, all behind one interface.

``method.predict(case_input, members, seed)`` returns ``members`` RingTrajectory objects at
exactly ``case_input.out_times`` (the first time is the start; it holds the given start
ring). Each method works at its own number of bins; the metrics pool everything to the
suite's evaluation resolution, so a method's bin count must be a multiple of it. The two
baselines run at ``baseline_bins(eval_bins)``: 256 bins, or the evaluation resolution if
that is larger.

Method specs used by ``scripts/bench_run.py``:

* ``persistence``                 start ring kept, front advanced at the recent growth rate
* ``walk[:<dataset dir>]``        boundary random walk, fitted on the dataset's training colonies
* ``ar:<model dir>[:dt]``         autoregressive ring flow model (refm.ml.flow), rollout step dt
* ``kymo:<model dir>``            whole-trajectory flow model (refm.ml.kymo)
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..data.format import RingTrajectory


@dataclass
class CaseInput:
    """What a method may see: the past (full resolution) and the future treatment plan."""

    case_id: str
    history: RingTrajectory  # steps 0, 2, ..., start at full resolution
    plan: np.ndarray  # per-step treatment plan
    out_times: np.ndarray  # first entry = start

    @property
    def start(self) -> float:
        return float(self.out_times[0])

    def history_at(self, n_bins: int) -> RingTrajectory:
        return self.history.pool(n_bins)


def _ring_at(hist: RingTrajectory, t: float) -> int:
    k = int(np.argmin(np.abs(hist.time - t)))
    if abs(hist.time[k] - t) > 1e-6:
        raise ValueError(f"history has no ring at step {t}")
    return k


def recent_growth(hist: RingTrajectory, t: float, span: int) -> np.ndarray:
    """Growth per step over the ``span`` steps before ``t``."""
    k1, k0 = _ring_at(hist, t), _ring_at(hist, t - span)
    return (hist.radius[k1] - hist.radius[k0]) / float(span)


def _subsample(trajs: list[RingTrajectory], times: np.ndarray, label: str) -> list[RingTrajectory]:
    out = []
    for tr in trajs:
        idx = [int(np.argmin(np.abs(tr.time - t))) for t in times]
        if np.max(np.abs(tr.time[idx] - times)) > 1e-6:
            raise ValueError(f"{label}: produced times {tr.time.tolist()} do not cover {times.tolist()}")
        out.append(RingTrajectory(fraction=tr.fraction[idx], radius=tr.radius[idx], time=np.asarray(times, float),
                                  treatment_on=tr.treatment_on[idx], meta=dict(tr.meta, method=label)))
    return out


def baseline_bins(eval_bins: int | None = None, minimum: int = 256) -> int:
    """Resolution for the baselines: the smallest multiple of ``eval_bins`` that is at least ``minimum``."""
    if not eval_bins:
        return minimum
    return int(eval_bins) * -(-minimum // int(eval_bins))


class Persistence:
    """Reference: nothing changes except that every bin keeps advancing at its recent speed."""

    label = "persistence"
    n_bins = 256

    def __init__(self, n_bins: int = 256):
        self.n_bins = n_bins

    def predict(self, x: CaseInput, members: int, seed: int = 0) -> list[RingTrajectory]:
        h = x.history_at(self.n_bins)
        k = _ring_at(h, x.start)
        g = recent_growth(h, x.start, 8)
        times = x.out_times
        f = np.repeat(h.fraction[k][None], len(times), 0)
        r = h.radius[k][None] + (times - x.start)[:, None] * g[None]
        plan = np.asarray(x.plan)
        tr = RingTrajectory(fraction=f, radius=r, time=times,
                            treatment_on=plan[np.clip(times.astype(int), 0, len(plan) - 1)].astype(bool),
                            meta={"method": self.label})
        return [tr] * members


class BoundaryWalkMethod:
    """The fitted boundary random walk (refm.baselines)."""

    n_bins = 256

    def __init__(self, params, label: str = "walk", n_bins: int = 256):
        self.params = params
        self.label = label
        self.n_bins = n_bins

    @classmethod
    def fit(cls, dataset_dir: str | Path, n_bins: int = 256, cache: Path | None = None) -> "BoundaryWalkMethod":
        """Fit α and D on the dataset's training colonies at ``n_bins`` bins, and predict at that resolution."""
        from ..baselines import BoundaryWalk, fit_boundary_walk
        from ..data.format import load_rings

        if cache is not None and cache.exists():
            return cls(BoundaryWalk(**json.loads(cache.read_text())), n_bins=n_bins)
        trajs = [t for t in load_rings(Path(dataset_dir) / "rings_full.h5")[0] if t.meta.get("split") == "train"]
        params = fit_boundary_walk([t.pool(n_bins) for t in trajs])
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(params.to_dict()))
        return cls(params, n_bins=n_bins)

    def predict(self, x: CaseInput, members: int, seed: int = 0) -> list[RingTrajectory]:
        from ..baselines import rollout_boundary_walk

        h = x.history_at(self.n_bins)
        k = _ring_at(h, x.start)
        dt = int(x.out_times[1] - x.out_times[0])
        g0 = recent_growth(h, x.start, dt)
        ens = rollout_boundary_walk(self.params, h.fraction[k], h.radius[k], g0, x.start, np.asarray(x.plan, float),
                                    float(x.out_times[-1]), dt, members, seed=seed)
        return _subsample(ens, x.out_times, self.label)


class ARFlowMethod:
    """Autoregressive ring flow model; uses the history the model was trained with."""

    def __init__(self, model_dir: str | Path, dt: int | None = None, device: str = "auto", euler_steps: int = 20,
                 label: str | None = None):
        from ..ml.flow import load_model

        self.model, self.cfg = load_model(model_dir, device=device)
        self.n_bins = self.cfg.n_bins
        self.history = int(getattr(self.cfg, "history", 1))
        self.history_dt = int(getattr(self.cfg, "history_dt", 0) or 2)
        self.dt = int(dt or (self.history_dt if self.history > 1 else 4))
        self.euler = euler_steps
        self.label = label or f"ar:{Path(model_dir).name}"

    def predict(self, x: CaseInput, members: int, seed: int = 0) -> list[RingTrajectory]:
        from ..ml.flow import rollout_ensemble

        h = x.history_at(self.n_bins)
        k = _ring_at(h, x.start)
        if self.history > 1:
            g0 = np.stack([recent_growth(h, x.start - j * self.history_dt, self.history_dt) for j in range(self.history)])
        else:
            g0 = recent_growth(h, x.start, self.history_dt)
        ens = rollout_ensemble(self.model, h.fraction[k], h.radius[k], g0, x.start, np.asarray(x.plan, float),
                               float(x.out_times[-1]), self.dt, members, n_steps=self.euler, seed=seed)
        return _subsample(ens, x.out_times, self.label)


class KymoMethod:
    """Whole-trajectory flow model: the full future kymograph in one sample."""

    def __init__(self, model_dir: str | Path, device: str = "auto", euler_steps: int = 20, label: str | None = None):
        from ..ml.kymo import load_kymo

        self.model, self.cfg = load_kymo(model_dir, device=device)
        self.n_bins = self.cfg.n_bins
        self.euler = euler_steps
        self.label = label or f"kymo:{Path(model_dir).name}"

    def predict(self, x: CaseInput, members: int, seed: int = 0) -> list[RingTrajectory]:
        from ..ml.kymo import sample_kymo

        h = x.history_at(self.n_bins)
        ens = sample_kymo(self.model, self.cfg, h, x.start, np.asarray(x.plan, float), members, n_steps=self.euler,
                          seed=seed)
        return _subsample(ens, x.out_times, self.label)


def make_method(spec: str, device: str = "auto", euler_steps: int = 20, cache_dir: Path | None = None,
                eval_bins: int | None = None):
    """Build a method from a spec string (see module docstring).

    ``eval_bins`` is the suite's evaluation resolution; it sets the baselines' resolution.
    """
    kind, _, rest = spec.partition(":")
    n = baseline_bins(eval_bins)
    if kind == "persistence":
        return Persistence(n_bins=n)
    if kind == "walk":
        data = rest or "data/lattice_v2"
        cache = (cache_dir / f"walk_{Path(data).name}_{n}.json") if cache_dir else None
        m = BoundaryWalkMethod.fit(data, n_bins=n, cache=cache)
        m.label = f"walk:{Path(data).name}"
        return m
    if kind == "ar":
        path, _, dt = rest.partition(":")
        return ARFlowMethod(path, dt=int(dt) if dt else None, device=device, euler_steps=euler_steps)
    if kind == "kymo":
        return KymoMethod(rest, device=device, euler_steps=euler_steps)
    raise ValueError(f"unknown method spec {spec!r}")


def timed_predict(method, x: CaseInput, members: int, seed: int) -> tuple[list[RingTrajectory], float]:
    t0 = time.time()
    out = method.predict(x, members, seed)
    return out, time.time() - t0
