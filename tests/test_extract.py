import numpy as np
import pytest

from refm.labels import EMPTY, RESISTANT, SENSITIVE
from refm.rings import (
    estimate_center,
    extract_movie,
    extract_ring,
    labels_from_masks,
    n_bins_for_radius,
)


def polar_grid(size):
    c = (size - 1) / 2
    yy, xx = np.mgrid[:size, :size]
    r = np.hypot(yy - c, xx - c)
    theta = np.mod(np.arctan2(yy - c, xx - c), 2 * np.pi)
    return (c, c), r, theta


def disk(size, radius, label=SENSITIVE):
    center, r, _ = polar_grid(size)
    img = np.zeros((size, size), np.int8)
    img[r <= radius] = label
    return center, img


def test_uniform_disk():
    center, img = disk(301, 100)
    ring = extract_ring(img, center, 256)
    np.testing.assert_allclose(ring.radius, 100.0, atol=0.6)
    assert abs(ring.radius.mean() - 100.0) < 0.05
    assert np.all(ring.fraction == 0)
    assert np.all(ring.n_crossings == 1)


def test_resistant_sector_width_and_fractional_bins():
    size, R, N = 401, 150, 64
    center, r, theta = polar_grid(size)
    a, b = 1.0, 1.0 + 0.37  # sector edges fall inside bins
    img = np.zeros((size, size), np.int8)
    img[r <= R] = SENSITIVE
    img[(r <= R) & (theta >= a) & (theta < b)] = RESISTANT
    ring = extract_ring(img, center, N)
    width = ring.fraction.sum() * 2 * np.pi / N
    assert width == pytest.approx(b - a, abs=2.0 / R)
    edges = 2 * np.pi * np.arange(N + 1) / N
    overlap = np.clip(np.minimum(edges[1:], b) - np.maximum(edges[:-1], a), 0, None) / (2 * np.pi / N)
    np.testing.assert_allclose(ring.fraction, overlap, atol=0.1)
    # edge bins are genuinely fractional
    assert np.any((ring.fraction > 0.1) & (ring.fraction < 0.9))


def test_subbin_sector_not_lost():
    size, R, N = 401, 150, 32  # bin ~29 px wide at the front
    center, r, theta = polar_grid(size)
    img = np.zeros((size, size), np.int8)
    img[r <= R] = SENSITIVE
    img[(r <= R) & (np.abs(theta - 2.0) < 2.0 / R)] = RESISTANT  # ~4 px wide
    ring = extract_ring(img, center, N)
    assert 0 < ring.fraction.max() < 0.5
    assert ring.fraction.sum() * 2 * np.pi / N * R == pytest.approx(4.0, abs=1.5)


def test_radius_profile():
    size, N = 401, 128
    center, r, theta = polar_grid(size)
    profile = lambda th: 120 + 15 * np.cos(3 * th)
    img = np.where(r <= profile(theta), SENSITIVE, EMPTY).astype(np.int8)
    ring = extract_ring(img, center, N)
    th = 2 * np.pi * (np.arange(N) + 0.5) / N
    np.testing.assert_allclose(ring.radius, profile(th), atol=0.75)


def test_cell_width_scaling():
    center, img = disk(301, 100)
    ring = extract_ring(img, center, 128, cell_width_px=4.0)
    np.testing.assert_allclose(ring.radius, 100.0 / 4, atol=0.15)


def _random_colony(size=201, seed=0):
    rng = np.random.default_rng(seed)
    center, r, theta = polar_grid(size)
    prof = 70 + 3 * np.sin(5 * theta) + 2 * np.cos(11 * theta + 1)
    img = np.where(r <= prof, SENSITIVE, EMPTY).astype(np.int8)
    for a in rng.uniform(0, 2 * np.pi, 6):
        img[(r <= prof) & (np.abs(np.angle(np.exp(1j * (theta - a)))) < 0.15)] = RESISTANT
    return center, img


def test_rotation_is_circular_shift():
    center, img = _random_colony()
    N = 128
    a = extract_ring(img, center, N)
    b = extract_ring(np.rot90(img), center, N)  # rotates by -90 deg in (row, col) angle
    np.testing.assert_allclose(b.radius, np.roll(a.radius, -N // 4), atol=0.3)
    np.testing.assert_allclose(b.fraction, np.roll(a.fraction, -N // 4), atol=0.05)


def test_reflection_reverses_ring():
    center, img = _random_colony()
    N = 128
    a = extract_ring(img, center, N)
    b = extract_ring(img[:, ::-1], center, N)  # x -> -x: theta -> pi - theta
    idx = (N // 2 - 1 - np.arange(N)) % N
    np.testing.assert_allclose(b.radius, a.radius[idx], atol=0.3)
    np.testing.assert_allclose(b.fraction, a.fraction[idx], atol=0.05)


def test_fold_over_detected():
    size, N = 301, 128
    center, r, theta = polar_grid(size)
    img = np.zeros((size, size), np.int8)
    img[r <= 100] = SENSITIVE
    # stalk from the disk out to an overhanging arc
    img[(r > 100) & (r <= 125) & (theta >= 0.2) & (theta < 0.25)] = RESISTANT
    img[(r >= 115) & (r <= 125) & (theta >= 0.2) & (theta < 0.6)] = RESISTANT
    ring = extract_ring(img, center, N)
    th = 2 * np.pi * (np.arange(N) + 0.5) / N
    under = (th > 0.3) & (th < 0.55)
    assert np.all(ring.n_crossings[under] == 2)
    np.testing.assert_allclose(ring.radius[under], 125.0, atol=0.75)
    far = (th > 1.0) & (th < 6.0)
    assert np.all(ring.n_crossings[far] == 1)


def test_labels_from_masks_resistant_wins():
    s = np.array([[1, 1, 0]], bool)
    r = np.array([[0, 1, 1]], bool)
    np.testing.assert_array_equal(labels_from_masks(s, r), [[SENSITIVE, RESISTANT, RESISTANT]])


def test_estimate_center():
    img = np.zeros((50, 60), np.int8)
    img[10:21, 30:41] = SENSITIVE
    np.testing.assert_allclose(estimate_center(img), [15, 35])


def test_n_bins_for_radius():
    assert n_bins_for_radius(100) == 640  # ceil(628.3) -> 640
    assert n_bins_for_radius(100, cell_width=2.0, multiple=1) == 315


def test_extract_movie_uses_first_frame_center():
    _, a = disk(201, 30)
    b = np.zeros_like(a)
    b[:, :] = a
    b[0:5, 0:5] = SENSITIVE  # would shift a per-frame centroid
    traj = extract_movie([a, b], [0.0, 1.0], [False, True], 64)
    np.testing.assert_allclose(traj.center, [100, 100])
    assert traj.n_frames == 2 and traj.n_bins == 64
