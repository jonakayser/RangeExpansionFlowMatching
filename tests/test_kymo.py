import numpy as np
import pytest

torch = pytest.importorskip("torch")

from refm.data import RingTrajectory  # noqa: E402
from refm.ml.kymo import (KymoConfig, KymoDataset, build_kymo, load_kymo, masked_cfm_loss,  # noqa: E402
                          masked_cfm_loss_chunked, sample_kymo, train_kymo)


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
