import math
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from refm.data import RingTrajectory  # noqa: E402
from refm.ml.kymo import (AngleAttention, KymoConfig, KymoDataset, TimeAttention, _rope, build_kymo,  # noqa: E402
                          load_kymo, masked_cfm_loss, masked_cfm_loss_chunked, sample_kymo, train_kymo)


def toy(seed, T=41, N=32):
    """Frames every 2 steps from 0 to 80; one sector widening 1 bin every 4 steps; treatment from step 40."""
    rng = np.random.default_rng(seed)
    f = np.zeros((T, N))
    a = int(rng.integers(N))
    for k in range(T):
        f[k, (a + np.arange(4 + k // 2)) % N] = 1
    r = 100 + 7 * 2 * np.arange(T)[:, None] + rng.normal(0, 0.5, (T, N))
    plan = [0] * 40 + [1] * 60
    return RingTrajectory(fraction=f, radius=r, time=2.0 * np.arange(T),
                          treatment_on=np.asarray(plan)[::2][:T] > 0, meta={"treatment_plan": plan})


CFG = dict(n_bins=32, frames=4, dt=8, history=2, t_max=80, width=8, mults=(1, 2, 2), emb_dim=32, batch_size=8,
           steps=30, warmup=5, log_every=10, eval_every=15, threads=1)


def test_dataset_windows_and_mask():
    cfg = KymoConfig(**CFG)
    ds = KymoDataset([toy(0)], cfg)
    i, k = ds.index[0]
    assert k == 8  # 2 history intervals of 8 steps = 8 frames of 2 steps
    cond, x1, glob, valid = ds.item(0)
    assert cond.shape == (cfg.cond_channels, 4, 32) and x1.shape == (2, 4, 32) and glob.shape == (3,)
    assert valid.tolist() == [1, 1, 1, 1]
    tr = toy(0)
    np.testing.assert_allclose(x1[0, 0], 2 * tr.fraction[k + 4] - 1)
    np.testing.assert_allclose(x1[1, 0], (tr.radius[k + 4] - tr.radius[k]) / 8 / 8 - 1, atol=1e-5)
    # a late start: frames after step 80 are masked
    last = max(j for j in range(len(ds)) if ds.index[j][1] == 36)
    *_, v = ds.item(last)
    assert v.tolist() == [1, 0, 0, 0]
    # treatment share per future interval follows the plan (onset step 40)
    cond, *_ = ds.item(int(np.flatnonzero(ds.index[:, 1] == 16)[0]))  # t0 = 32
    np.testing.assert_allclose(cond[2 + 2 * 2, :, 0], [0, 1, 1, 1])


def test_unet_rotation_equivariance():
    cfg = KymoConfig(**CFG)
    m = build_kymo(cfg).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
        x, c = torch.randn(2, 2, 4, 32), torch.randn(2, cfg.cond_channels, 4, 32)
        t, g = torch.rand(2), torch.randn(2, 3)
        y = m(x, t, c, g)
        y2 = m(torch.roll(x, 8, -1), t, torch.roll(c, 8, -1), g)
    torch.testing.assert_close(torch.roll(y, 8, -1), y2, atol=1e-4, rtol=1e-4)


def test_chunked_validation_loss_matches():
    cfg = KymoConfig(**CFG)
    ds = KymoDataset([toy(s) for s in range(3)], cfg)
    cond, x1, glob, mask = (torch.from_numpy(a) for a in ds.batch(np.arange(len(ds))))
    m = build_kymo(cfg).eval()
    with torch.no_grad():
        full = masked_cfm_loss(m, cond, x1, glob, mask, "logit_normal", torch.Generator().manual_seed(5))
    chunked = masked_cfm_loss_chunked(m, cond, x1, glob, mask, "logit_normal", torch.Generator().manual_seed(5), chunk=7)
    assert 0 < len(ds) % 7  # the last chunk is partial
    torch.testing.assert_close(chunked, full, rtol=1e-5, atol=1e-6)


def test_train_and_sample(tmp_path):
    cfg = KymoConfig(**CFG)
    hist = train_kymo([toy(s) for s in range(5)], [toy(9)], cfg, tmp_path, log=lambda s: None)
    assert hist["loss"][-1] < hist["loss"][0] and hist["best_step"] in hist["valid_step"]
    model, cfg2 = load_kymo(tmp_path)
    tr = toy(7)
    plan = np.asarray(tr.meta["treatment_plan"], float)
    ens = sample_kymo(model, cfg2, tr, 32.0, plan, members=3, n_steps=4)
    assert len(ens) == 3
    np.testing.assert_array_equal(ens[0].time, [32, 40, 48, 56, 64])
    np.testing.assert_array_equal(ens[0].fraction[0], tr.fraction[16])
    assert np.all(np.diff(ens[0].radius, axis=0) >= 0)
    assert ens[0].treatment_on.tolist() == [False, True, True, True, True]
    late = sample_kymo(model, cfg2, tr, 72.0, plan, members=1, n_steps=2)
    np.testing.assert_array_equal(late[0].time, [72, 80])


# ------------------------------------------------------------------ attention options
ATTN_OPTIONS = {
    "t_attn": dict(t_attn=True),
    "t_attn_no_history": dict(t_attn=True, t_attn_history=False),
    "t_attn_window": dict(t_attn=True, t_attn_window=2),
    "a_attn": dict(a_attn_levels=2),
    "hist_film": dict(hist_film=True),
    "all": dict(t_attn=True, t_attn_window=1, a_attn_levels=1, hist_film=True),
}
# 8 frames, so that two levels (8 and 4 time rows) get temporal attention
ATTN_CFG = dict(CFG, frames=8, attn_head_dim=4)


def _perturb(m, seed=0, scale=0.05):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(scale * torch.randn(p.shape, generator=g))


def test_flags_off_matches_golden():
    """With every option off the network is the one from before the options existed: same parameters, same output.

    tests/data/kymo_golden.pt was written with that earlier code: parameter names and shapes, inputs,
    and the output for weights drawn in sorted-name order from a seeded generator."""
    gold = torch.load(Path(__file__).parent / "data" / "kymo_golden.pt", weights_only=True)
    cfg = KymoConfig(n_bins=32, frames=4, dt=8, history=2, t_max=80, width=8, mults=(1, 2, 2), emb_dim=32)
    m = build_kymo(cfg).eval()
    sd = m.state_dict()
    assert [(k, tuple(sd[k].shape)) for k in sorted(sd)] == [tuple(e) for e in gold["keys"]]
    g = torch.Generator().manual_seed(1)
    m.load_state_dict({k: 0.2 * torch.randn(sd[k].shape, generator=g) for k in sorted(sd)})
    with torch.no_grad():
        y = m(gold["x"], gold["t"], gold["cond"], gold["glob"])
    torch.testing.assert_close(y, gold["y"], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("name", list(ATTN_OPTIONS))
def test_attention_options_start_as_plain_unet(name):
    """New modules are built after the U-Net and start as the identity: same seed, same function."""
    x, c = torch.randn(2, 2, 8, 32), torch.randn(2, 2 + 2 * 2 + 4, 8, 32)
    t, g = torch.rand(2), torch.randn(2, 3)
    torch.manual_seed(0)
    plain = build_kymo(KymoConfig(**ATTN_CFG)).eval()
    torch.manual_seed(0)
    m = build_kymo(KymoConfig(**ATTN_CFG, **ATTN_OPTIONS[name])).eval()
    assert sum(p.numel() for p in m.parameters()) > sum(p.numel() for p in plain.parameters())
    with torch.no_grad():
        torch.testing.assert_close(m(x, t, c, g), plain(x, t, c, g), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("name", list(ATTN_OPTIONS))
def test_attention_options_rotation_equivariance(name):
    """Rotating the input rotates the output, for shifts by whole bins of the coarsest level (here 4)."""
    cfg = KymoConfig(**ATTN_CFG, **ATTN_OPTIONS[name])
    m = build_kymo(cfg).eval()
    _perturb(m)  # the zero-initialised gates must be open for the attention to matter
    x, c = torch.randn(2, 2, 8, 32), torch.randn(2, cfg.cond_channels, 8, 32)
    t, g = torch.rand(2), torch.randn(2, 3)
    with torch.no_grad():
        y = m(x, t, c, g)
        plain = build_kymo(KymoConfig(**ATTN_CFG)).eval()  # the same U-Net weights without the option
        plain.load_state_dict({k: v for k, v in m.state_dict().items() if k in plain.state_dict()})
        assert not torch.allclose(y, plain(x, t, c, g), atol=1e-3)
        for s in (4, 12, -8):
            y2 = m(torch.roll(x, s, -1), t, torch.roll(c, s, -1), g)
            torch.testing.assert_close(torch.roll(y, s, -1), y2, atol=1e-4, rtol=1e-4)


def test_angle_attention_equivariant_to_every_shift():
    """Whole-number frequencies around the ring: the angle attention commutes with any rotation."""
    m = AngleAttention(8, 6, head_dim=4)
    _perturb(m, scale=0.3)
    h, emb = torch.randn(2, 8, 3, 20), torch.randn(2, 6)
    with torch.no_grad():
        y = m(h, emb)
        for s in (1, 7):
            torch.testing.assert_close(m(torch.roll(h, s, -1), emb), torch.roll(y, s, -1), atol=1e-5, rtol=1e-5)


def test_time_attention_depends_only_on_step_differences():
    """Rotary positions: shifting every step (frames and history) by the same amount changes nothing,
    while changing the spacing does."""
    m = TimeAttention(8, 6, head_dim=4, hist_dim=5)
    _perturb(m, scale=0.3)
    h, emb, hist = torch.randn(2, 8, 4, 10), torch.randn(2, 6), torch.randn(2, 3, 10, 5)
    pos, hpos = torch.tensor([8.0, 16, 24, 32]), torch.tensor([0.0, -8, -16])
    with torch.no_grad():
        y = m(h, emb, pos, hist, hpos)
        torch.testing.assert_close(m(h, emb, pos + 37, hist, hpos + 37), y, atol=1e-5, rtol=1e-5)
        assert not torch.allclose(m(h, emb, torch.tensor([4.0, 8, 12, 16]), hist, hpos), y, atol=1e-3)


def test_time_attention_window_matches_reference():
    """Windowed temporal attention (bias through extra dimensions) against a direct per-bin computation."""
    B, C, T, N, Hn, D, w = 2, 8, 5, 9, 3, 6, 2
    m = TimeAttention(C, 6, head_dim=4, window=w, hist_dim=D)
    _perturb(m, scale=0.3)
    h, emb = torch.randn(B, C, T, N), torch.randn(B, 6)
    pos, hist, hpos = 8.0 * torch.arange(1, T + 1), torch.randn(B, Hn, N, D), -8.0 * torch.arange(Hn)
    with torch.no_grad():
        y = m(h, emb, pos, hist, hpos)
        x = h.permute(0, 3, 2, 1)
        xn, gate = m.ada(x, emb)
        q, k, v = m.qkv(xn).reshape(B, N, T, 3, m.heads, m.hd).permute(3, 0, 1, 4, 2, 5)
        q, k = _rope(q, pos[:, None] * m.freqs), _rope(k, pos[:, None] * m.freqs)
        hk, hv = m.hkv(m.hnorm(hist)).reshape(B, Hn, N, 2, m.heads, m.hd).permute(3, 0, 2, 4, 1, 5)
        k, v = torch.cat([k, _rope(hk, hpos[:, None] * m.freqs)], 3), torch.cat([v, hv], 3)
        out = torch.zeros(B, N, m.heads, T, m.hd)
        for n in range(N):
            ks = torch.cat([k[:, (n + o - w) % N] for o in range(2 * w + 1)], dim=2)
            vs = torch.cat([v[:, (n + o - w) % N] for o in range(2 * w + 1)], dim=2)
            bias = m.angle_bias.repeat_interleave(k.shape[3], dim=1)
            a = q[:, n] @ ks.transpose(-1, -2) / math.sqrt(m.hd) + bias[None, :, None, :]
            out[:, n] = a.softmax(-1) @ vs
        ref = (x + gate * m.proj(out.transpose(2, 3).reshape(B, N, T, C))).permute(0, 3, 2, 1)
    torch.testing.assert_close(y, ref, atol=1e-5, rtol=1e-5)


def test_attention_train_load_and_sample(tmp_path):
    cfg = KymoConfig(**dict(CFG, frames=8, steps=12, eval_every=12, log_every=4), **ATTN_OPTIONS["all"])
    hist = train_kymo([toy(s) for s in range(4)], [toy(9)], cfg, tmp_path, log=lambda s: None)
    assert np.isfinite(hist["loss"]).all()
    model, cfg2 = load_kymo(tmp_path)
    assert (cfg2.t_attn, cfg2.t_attn_window, cfg2.a_attn_levels, cfg2.hist_film) == (True, 1, 1, True)
    assert set(model.t_attn) == {"down0", "down1", "up0", "up1"}  # levels with at least 4 time rows
    tr = toy(7)
    ens = sample_kymo(model, cfg2, tr, 32.0, np.asarray(tr.meta["treatment_plan"], float), members=2, n_steps=3)
    assert len(ens) == 2 and np.isfinite(ens[0].radius).all()
