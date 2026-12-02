import numpy as np

from refm.rings.project import project_sectors


def test_projection_cleans_noise_but_keeps_edges_and_narrow_sectors():
    f = np.zeros(20, np.float32)
    f[5:9] = [0.9, 1.0, 0.8, 0.95]  # a sector, slightly noisy inside
    f[4], f[9] = 0.3, 0.6           # 0.6 joins the run; 0.3 is a sub-bin edge
    f[10] = 0.4                     # edge next to the run -> kept
    f[15] = 0.35                    # narrow isolated sector -> kept
    f[[0, 2, 18]] = [0.08, 0.1, 0.12]  # noise -> removed
    p = project_sectors(f)
    np.testing.assert_allclose(p[5:10], 1.0)
    assert p[4] == np.float32(0.3) and p[10] == np.float32(0.4)
    assert p[15] == np.float32(0.35)
    assert p[0] == p[2] == p[18] == 0


def test_projection_wraps_and_batches():
    f = np.zeros((2, 8), np.float32)
    f[0, [0, 7]] = 1.0
    f[0, 1] = 0.2  # edge of the wrapped run
    f[1] = 0.9
    p = project_sectors(f)
    assert p[0, 1] == np.float32(0.2) and p[0, 6] == 0
    np.testing.assert_allclose(p[1], 1.0)
