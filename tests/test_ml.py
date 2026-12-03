import numpy as np
import pytest

torch = pytest.importorskip("torch")

from refm.data import RingTrajectory  # noqa: E402
from refm.ml.data import Encoding, PairDataset, interval_treatment  # noqa: E402
from refm.ml.flow import TrainConfig, cfm_loss, rollout_ensemble, sample, train  # noqa: E402
from refm.ml.model import RingUNet  # noqa: E402


def toy_traj(seed, T=12, N=64):
    rng = np.random.default_rng(seed)
    f = np.zeros((T, N))
    a, w = rng.integers(N), 8 + rng.integers(8)
    for t in range(T):
        f[t, (a + np.arange(w + t)) % N] = 1
    r = 100 + 8 * np.arange(T)[:, None] + rng.normal(0, 1, (T, N))
    plan = [0] * 10 + [1] * (2 * T + 10)
    return RingTrajectory(fraction=f, radius=r, time=np.arange(T) * 2.0, treatment_on=np.asarray(plan)[::2][:T] > 0,
                          meta={"treatment_plan": plan})


def test_unet_shapes_and_rotation_equivariance():
    torch.manual_seed(0)
    m = RingUNet(width=16, mults=(1, 2, 2)).eval()
    x, cond = torch.randn(2, 2, 64), torch.randn(2, 3, 64)
    t, glob = torch.rand(2), torch.randn(2, 5)
    with torch.no_grad():
        # make the zero-initialised output path non-trivial
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
        y = m(x, t, cond, glob)
        y_shift = m(torch.roll(x, 8, -1), t, torch.roll(cond, 8, -1), glob)
    assert y.shape == (2, 2, 64)
    torch.testing.assert_close(torch.roll(y, 8, -1), y_shift, atol=1e-4, rtol=1e-4)


def test_pairs_and_encoding_roundtrip():
    tr = toy_traj(0)
    ds = PairDataset([tr], strides=(1, 2))
    assert len(ds) == (12 - 2) + (12 - 3)
    cond, x1, glob = ds.item(0)
    assert cond.shape == (3, 64) and x1.shape == (2, 64) and glob.shape == (5,)
    enc = Encoding()
    i, k, m = ds.index[0]
    f, r, _ = enc.decode_target(x1[None], tr.radius[k][None].astype(np.float32), 2.0 * m, snap=0)
    np.testing.assert_allclose(f[0], tr.fraction[k + m], atol=1e-6)
    np.testing.assert_allclose(r[0], tr.radius[k + m], atol=1e-3)


def test_interval_treatment():
    plan = np.array([0, 0, 0, 1, 1, 1, 0, 0], float)
    share, now, tau = interval_treatment(plan, 2, 2)
    assert share == 0.5 and not now and np.isnan(tau)
    share, now, tau = interval_treatment(plan, 4, 2)
    assert share == 1.0 and now and tau == 1.0


def test_training_reduces_loss_and_rollout(tmp_path):
    trajs = [toy_traj(s) for s in range(6)]
    cfg = TrainConfig(n_bins=64, width=16, mults=(1, 2, 2), batch_size=16, steps=60, warmup=10, log_every=20,
                      eval_every=20, threads=1)
    hist = train(trajs[:5], trajs[5:], cfg, tmp_path, log=lambda s: None)
    assert hist["loss"][-1] < hist["loss"][0]
    assert (tmp_path / "model.pt").exists() and (tmp_path / "config.json").exists()
    assert hist["valid_step"] == [20, 40, 60]
    assert hist["best_valid_loss"] == min(hist["valid_loss"])
    assert hist["best_step"] == hist["valid_step"][int(np.argmin(hist["valid_loss"]))]
    from refm.ml.flow import load_model

    model, _ = load_model(tmp_path)
    tr = trajs[5]
    ens = rollout_ensemble(model, tr.fraction[2], tr.radius[2], (tr.radius[2] - tr.radius[1]) / 2, 4.0,
                           np.asarray(tr.meta["treatment_plan"], float), 16.0, 4, members=3, n_steps=4)
    assert len(ens) == 3 and ens[0].n_frames == 4
    assert np.all((ens[0].fraction >= 0) & (ens[0].fraction <= 1))
    assert np.all(np.diff(ens[0].radius, axis=0) >= 0)


def test_cfm_loss_scalar():
    m = RingUNet(width=16, mults=(1, 2))
    loss = cfm_loss(m, torch.randn(4, 3, 32), torch.randn(4, 2, 32), torch.randn(4, 5), "uniform",
                    torch.Generator().manual_seed(0))
    assert loss.ndim == 0 and loss.item() > 0
    x = sample(m.eval(), torch.randn(2, 3, 32), torch.randn(2, 5), n_steps=3)
    assert x.shape == (2, 2, 32)


def test_history_conditioning_and_rollout(tmp_path):
    trajs = [toy_traj(s, T=16) for s in range(6)]
    ds = PairDataset(trajs, strides=(2,), history=3, history_dt=4)
    cond, x1, glob = ds.item(0)
    assert cond.shape == (5, 64)
    i, k, m = ds.index[0]
    assert k == 6  # 3 intervals of 4 steps = 6 frames of 2 steps
    g = ds.growth_history(trajs[i], k)
    np.testing.assert_allclose(g[0], (trajs[i].radius[k] - trajs[i].radius[k - 2]) / 4)
    cfg = TrainConfig(n_bins=64, width=16, mults=(1, 2), batch_size=8, steps=10, warmup=2, log_every=5,
                      eval_every=10, threads=1, history=3, history_dt=4, strides=(2,))
    train(trajs[:5], trajs[5:], cfg, tmp_path, log=lambda s: None)
    from refm.ml.flow import load_model

    model, cfg2 = load_model(tmp_path)
    assert cfg2.history == 3
    tr = trajs[5]
    g0 = np.stack([(tr.radius[6 - 2 * j] - tr.radius[4 - 2 * j]) / 4 for j in range(3)])
    ens = rollout_ensemble(model, tr.fraction[6], tr.radius[6], g0, 12.0, np.asarray(tr.meta["treatment_plan"], float),
                           28.0, 4, members=2, n_steps=2)
    assert ens[0].n_frames == 5
