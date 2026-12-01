"""Figures for inspecting ring trajectories (needs matplotlib)."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .data.format import RingTrajectory

LABEL_COLORS = ["#ffffff", "#7a8fa6", "#d1495b"]  # empty, sensitive, resistant


def plot_trajectory(
    traj: RingTrajectory,
    frames: Sequence[np.ndarray] | None = None,
    show: Sequence[int] | None = None,
    *,
    px_per_unit: float = 1.0,
    title: str | None = None,
):
    """Overview figure: label images with extracted fronts, time courses and kymographs.

    ``frames`` are the label images the rings came from (optional); ``px_per_unit``
    converts ring radii back to image pixels (1 / cell widths per pixel).
    Returns the matplotlib figure.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    T, N = traj.n_frames, traj.n_bins
    on = np.flatnonzero(traj.treatment_on)
    i_treat = int(on[0]) if on.size else None
    if show is None:
        show = sorted({0, i_treat if i_treat is not None else T // 2, T - 1})
    n_img = len(show) if frames is not None else 0

    fig = plt.figure(figsize=(4.2 * max(n_img, 3), 8.5), layout="constrained")
    gs = fig.add_gridspec(2, max(n_img, 3))
    th = 2 * np.pi * (np.arange(N) + 0.5) / N
    cy, cx = traj.center
    for col, i in enumerate(show if frames is not None else []):
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(frames[i], cmap=ListedColormap(LABEL_COLORS), vmin=0, vmax=2, interpolation="nearest")
        r = traj.radius[i] * px_per_unit
        x, y = cx + r * np.cos(th), cy + r * np.sin(th)
        ax.plot(np.r_[x, x[0]], np.r_[y, y[0]], color="k", lw=0.7)
        folded = traj.n_crossings[i] > 1
        ax.plot(x[folded], y[folded], ".", color="orange", ms=2.5)
        tag = " (treatment on)" if traj.treatment_on[i] else ""
        ax.set_title(f"t = {traj.time[i]:g}{tag}")
        ax.set_axis_off()

    row = 0 if frames is None else 1
    ax = fig.add_subplot(gs[row, 0])
    ax.plot(traj.time, np.nanmean(traj.fraction, 1), "o-", ms=3, label="mean resistant fraction at front")
    ax.plot(traj.time, traj.fold_fraction, "o-", ms=3, label="fraction of folded bins")
    ax.set_ylim(-0.02, 1.02)
    ax2 = ax.twinx()
    ax2.plot(traj.time, traj.radius.mean(1), "k--", lw=1, label="mean radius")
    ax2.plot(traj.time, traj.radius.max(1), "k:", lw=1, label="max radius")
    ax2.set_ylabel("radius (cell widths)")
    if i_treat is not None:
        ax.axvspan(traj.time[i_treat], traj.time[-1], color="0.92", zorder=0)
    ax.set_xlabel("time")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")

    # kymographs on the true (possibly irregular) time axis
    edges_t = np.r_[traj.time, traj.time[-1] + (traj.time[-1] - traj.time[-2] if T > 1 else 1)]
    edges_a = np.linspace(0, 360, N + 1)
    ax = fig.add_subplot(gs[row, 1])
    im = ax.pcolormesh(edges_a, edges_t, traj.fraction, cmap="magma", vmin=0, vmax=1)
    ax.invert_yaxis()
    ax.set_xlabel("angle (deg)")
    ax.set_ylabel("time")
    ax.set_title(f"resistant fraction, {N} bins")
    fig.colorbar(im, ax=ax)

    ax = fig.add_subplot(gs[row, 2])
    dr = traj.radius - traj.radius.mean(1, keepdims=True)
    lim = float(np.nanpercentile(np.abs(dr), 99)) or 1.0
    im = ax.pcolormesh(edges_a, edges_t, dr, cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax.invert_yaxis()
    ax.set_xlabel("angle (deg)")
    ax.set_title("r(theta, t) - mean r(t)")
    fig.colorbar(im, ax=ax)
    if title:
        fig.suptitle(title)
    return fig
