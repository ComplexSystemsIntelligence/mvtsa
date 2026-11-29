import os
import subprocess
import sys

import numpy as np
import pytest

from mvtsa import warping as wp
from mvtsa.datasets import make_cbf, make_correlation_switching, make_signatures
from mvtsa.distances import pairwise_distances


def brute_dtw(x, y):
    n, m = len(x), len(y)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = (x[i - 1] - y[j - 1]) ** 2 + min(D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])
    return D[n, m]


def test_dtw_matches_brute_force(rng):
    for _ in range(5):
        x, y = rng.normal(size=rng.integers(5, 15)), rng.normal(size=rng.integers(5, 15))
        assert wp.dtw(x, y) == pytest.approx(brute_dtw(x, y))
    x = rng.normal(size=12)
    assert wp.dtw(x, x) == 0
    r = wp.dtw_path(x, x[::-1])
    assert r.path[0].tolist() == [0, 0] and r.path[-1].tolist() == [11, 11]
    assert np.all(np.diff(r.path, axis=0) >= 0)
    assert r.normalized_distance <= r.distance


def test_dtw_variants(rng):
    a = np.sin(np.linspace(0, 6, 120))
    b = np.sin(np.linspace(0.4, 6.4, 100))
    d = wp.dtw(a, b)
    assert wp.dtw(a, b, window=0.1) >= d - 1e-12
    assert wp.dtw(a, b, window=("itakura", 2)) >= d - 1e-12
    assert np.isfinite(wp.dtw(a, b, step="symmetric2")) and np.isfinite(wp.dtw(a, b, step="asymmetric"))
    assert wp.dtw(a, b, normalize=True) < d
    assert wp.adtw(a, b, 0.0) == pytest.approx(d)
    assert wp.adtw(a, b, 1.0) > d
    assert wp.ddtw(a, b) >= 0 and wp.wdtw(a, b) >= 0
    assert wp.dtw_independent(np.c_[a, a], np.c_[b, b]) == pytest.approx(2 * d)
    assert wp.shape_dtw(a, b) >= 0
    fd, fpath = wp.fast_dtw(a, b, radius=3)
    assert fd >= d - 1e-9 and fd <= 3 * d + 1e-9
    assert wp.lb_kim(a, b) <= d + 1e-12
    q = rng.normal(size=60)
    c = rng.normal(size=60)
    assert wp.lb_keogh(q, c, 5) <= wp.dtw(q, c, window=5) + 1e-9
    M = wp.window_mask(10, 12, 0.2)
    assert M[0, 0] and M[-1, -1] and not M[0, -1]
    with pytest.raises(ValueError):
        wp.local_cost_matrix(np.zeros((5, 2)), np.zeros((5, 3)))
    for m in ("euclidean", "abs", "cosine", lambda u, v: float(np.abs(u - v).sum())):
        assert wp.local_cost_matrix(a[:5], b[:6], m).shape == (5, 6)


def test_subsequence(rng):
    q = np.sin(np.linspace(0, 3, 50))
    s = np.r_[np.zeros(100), np.sin(np.linspace(0, 3, 60)), np.zeros(50)]
    d, start, stop, prof = wp.subsequence_dtw(q, s)
    assert abs(start - 100) <= 3 and abs(stop - 160) <= 3 and len(prof) == len(s)


def test_edit_soft_kernels(rng):
    a = np.sin(np.linspace(0, 6, 80))
    b = np.sin(np.linspace(0.3, 6.3, 70))
    assert 0 <= wp.lcss(a, b) <= 1 and wp.lcss(a, a) == 0
    assert wp.edr(a, a) == 0 and wp.erp(a, a) == 0 and wp.twed(a, a) == pytest.approx(0)
    assert wp.msm(a, a) == 0 and wp.msm(a, b) > 0
    assert wp.erp(a, b) <= wp.erp(a, np.zeros(10)) + wp.erp(np.zeros(10), b) + 1e-9  # triangle inequality
    assert wp.soft_dtw(a, b, 1e-5) == pytest.approx(wp.dtw(a, b), rel=1e-2, abs=1e-2)
    v, E = wp.soft_dtw_alignment(a[:30], b[:25], 0.5)
    assert E.shape == (30, 25) and E[0, 0] == pytest.approx(1.0, abs=1e-6) and E[-1, -1] == pytest.approx(1.0, abs=1e-6)
    assert wp.soft_dtw_divergence(a, a, 1.0) == pytest.approx(0.0, abs=1e-9)
    assert wp.soft_dtw_divergence(a, b, 1.0) > 0
    assert wp.gak(a, a) == pytest.approx(1.0) and 0 < wp.gak(a, b) < 1
    assert wp.gak(a, b, triangular=20) > 0
    d, s = wp.sbd(a, np.r_[np.zeros(5), a[:-5]], return_shift=True)
    assert d < 0.05 and abs(s + 5) <= 1


def test_soft_dtw_gradient(rng):
    from mvtsa.warping import _dp

    C = np.abs(rng.normal(size=(5, 6)))
    g = 0.5
    R = _dp.soft_dtw_forward(C, g)
    E = _dp.soft_dtw_backward(C, R, g)
    h = 1e-6
    num = np.zeros_like(C)
    for i in range(5):
        for j in range(6):
            Cp = C.copy()
            Cp[i, j] += h
            num[i, j] = (_dp.soft_dtw_forward(Cp, g)[5, 6] - R[5, 6]) / h
    assert np.abs(num - E).max() < 1e-4


def test_cbdtw_family():
    data, lab = make_signatures(3, 5, random_state=0)
    m = wp.CBDTW(n_segments=6, n_components=2).fit(data)
    D = m.pairwise()
    assert D.shape == (15, 15) and np.allclose(D, D.T) and np.allclose(np.diag(D), 0)
    assert wp.loo_1nn_accuracy(D, lab) >= 0.8
    assert m.distance(0, 1) == pytest.approx(D[0, 1])
    assert m.distance(data[0], data[1]) == pytest.approx(D[0, 1])
    assert m.path(0, 1).shape[1] == 2
    for loc in wp.LOCAL_DISTANCES[:10]:
        m.local = loc
        assert np.isfinite(m.pairwise()).all(), loc
    m.local = wp.MixedSegmentDistance({"level": 1, "trend": 1, "structure": 1, "scale": 1, "duration": 1})
    assert np.isfinite(m.pairwise()).all()
    dyn = wp.CBDTW(6, 2, lags=1).fit(data)
    assert np.isfinite(dyn.pairwise()).all()
    rigid = wp.CBDTW(6, 2, warping=False).fit(data)
    assert np.isfinite(rigid.pairwise()).all()
    X, _, _ = make_correlation_switching(2, 100, random_state=0)
    assert wp.segpca_distance(X, X[::-1], 4, 1) >= 0
    with pytest.raises(ValueError):
        wp.MixedSegmentDistance({"color": 1})


def test_pla_measures_and_tow():
    X, y = make_cbf(10, random_state=0)
    acc = {}
    for kind in ("mpla", "spla", "mdpla"):
        p = wp.PLADistance(10, kind).fit(X)
        acc[kind] = wp.loo_1nn_accuracy(p.pairwise(), y)
    assert acc["mpla"] > 0.6
    best, scores = wp.learn_segment_weights(wp.PLADistance(10), X, y)
    assert max(scores.values()) >= max(acc.values()) - 1e-9
    p = wp.PLADistance(10, "mpla").fit(X)
    q = wp.PLADistance(10, "mdpla", weights=(0.5, 0.5)).fit(X)
    t_m = wp.tightness_of_warping(list(range(len(X))), p.path)
    t_md = wp.tightness_of_warping(list(range(len(X))), q.path)
    assert t_m >= 1 and t_md >= 1
    t = wp.tightness_of_warping(X, lambda a, b: wp.dtw_path(a, b).path, max_pairs=20, random_state=0)
    assert t >= 1
    st = wp.path_statistics(wp.dtw_path(X[0], X[1]).path)
    assert st["tightness"] >= 1 and 0 <= st["warping_amount"] <= 1
    assert len(wp.warping_function(wp.dtw_path(X[0], X[1]).path)) == len(X[0])


def test_learning_and_averaging():
    X, y = make_cbf(6, random_state=1)
    w, scores = wp.learn_window(X, y, candidates=(0.0, 0.1, None))
    assert w in scores
    ee = wp.ElasticEnsemble(("euclidean", "dtw", "erp")).fit(X, y)
    assert np.mean(ee.predict(X) == y) >= 0.8
    avg = wp.dba(X[:6], n_iter=5)
    assert avg.shape == X[0].shape
    sb = wp.soft_dtw_barycenter(X[:3], gamma=1.0, max_iter=10)
    assert sb.shape == X[0].shape
    med, k = wp.medoid(X[:5], return_index=True)
    assert 0 <= k < 5


def test_episode_alignment():
    from mvtsa.representation import triangular_episodes

    t = np.linspace(0.5, 2 * np.pi - 0.5, 200)
    e1 = triangular_episodes(np.sin(t), sigma=0)
    e2 = triangular_episodes(np.sin(t) * 2 + 1, sigma=0)
    s, pairs = wp.align_episodes(e1, e2)
    assert s == pytest.approx(10.0)
    assert wp.align_episodes(e1, e2, use_size=False)[0] == pytest.approx(10.0)
    assert wp.episode_distance(e1, e2) == pytest.approx(0.0)
    e3 = triangular_episodes(-np.sin(t), sigma=0)
    assert wp.episode_distance(e1, e3) > 0.5
    sc, pr = wp.align("ABC", "ABD", np.eye(7) * 10, gap=1.0)
    assert sc == 20 and len(pr) == 3
    sl, _ = wp.align("XABCX", "ABC", lambda a, b: 2.0 if a == b else -1.0, gap=1.0, method="local")
    assert sl == 6
    assert wp.episode_dtw(e1, e2) < wp.episode_dtw(e1, e3)


def test_pairwise_distances_parallel():
    X, y = make_cbf(4, random_state=0)
    D1 = pairwise_distances(X, metric="dtw")
    D2 = pairwise_distances(X, metric="dtw", n_jobs=2)
    assert np.allclose(D1, D2)
    D3 = pairwise_distances(X[:3], X[3:6], metric="lcss")
    assert D3.shape == (3, 3)
    from mvtsa.distances import is_elastic, pca_distance

    assert is_elastic("dtw") and not is_elastic("euclidean")
    assert pca_distance(np.c_[X[0], X[1]], np.c_[X[0], X[1]], 1) == pytest.approx(0.0, abs=1e-9)
    with pytest.raises(ValueError):
        pairwise_distances([X[0], X[1][:50]], metric="euclidean")


@pytest.mark.skipif(os.environ.get("MVTSA_DISABLE_NUMBA") == "1", reason="already pure Python")
def test_pure_python_path_gives_same_result():
    code = ("import numpy as np, mvtsa.warping as w; r=np.random.default_rng(1); a=r.normal(size=20); b=r.normal(size=25);"
            "print(repr(w.dtw(a,b)), repr(w.soft_dtw(a,b,0.5)), repr(w.msm(a,b)), repr(w.twed(a,b)))")
    env = dict(os.environ, MVTSA_DISABLE_NUMBA="1")
    out_py = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    out_nb = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert np.allclose([float(v) for v in out_py.split()], [float(v) for v in out_nb.split()])


def test_sequence_collections_favour_segment_level_warping():
    from mvtsa.datasets import make_correlation_sequences, make_dynamic_sequences
    from mvtsa.evaluation import mean_average_precision

    C, y = make_correlation_sequences(n_classes=3, n_per_class=6, random_state=0)
    assert len(C) == 18 and C[0].shape[1] == 8
    d_cb = wp.CBDTW(n_segments=8, n_components=2).fit(C).pairwise()
    assert mean_average_precision(d_cb, y) > 0.9
    D, yd = make_dynamic_sequences(n_classes=3, n_per_class=5, random_state=0)
    assert D[0].shape[1] == 2
    d_dyn = wp.CBDTW(n_segments=3, n_components=4, lags=2).fit(D).pairwise()
    assert mean_average_precision(d_dyn, yd) > 0.9


def test_random_time_warp_keeps_dimensionality():
    from mvtsa.datasets import random_time_warp

    assert random_time_warp(np.sin(np.linspace(0, 3, 50)), random_state=0).shape == (50,)
    assert random_time_warp(np.ones((40, 3)), length=30, random_state=0).shape == (30, 3)
