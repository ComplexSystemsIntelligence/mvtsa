import numpy as np
import pytest

from mvtsa import representation as rp
from mvtsa.datasets import make_correlation_switching, make_dynamic_switching


def test_pca_model_statistics(rng):
    t = rng.normal(size=(500, 1))
    X = np.hstack([t, 2 * t, -t]) + 0.05 * rng.normal(size=(500, 3))
    m = rp.PCAModel(0.95).fit(X)
    assert m.n_components_ == 1
    q, t2 = m.q_statistic(X), m.t2_statistic(X)
    lt, lq = m.control_limits(0.01)
    assert np.mean(q > lq) < 0.05 and np.mean(t2 > lt) < 0.05
    assert m.contributions(X, "Q").shape == X.shape
    assert m.contributions(X, "T2").shape == X.shape
    assert np.allclose(m.reconstruct(X), X, atol=0.5)
    assert rp.resolve_n_components(np.array([5, 3, 1, 1.0]), "kaiser") == 2
    with pytest.raises(ValueError):
        rp.resolve_n_components(np.ones(3), 5)
    dm = rp.PCAModel(2, lags=2).fit(X)
    assert dm.components_.shape == (9, 2)


def test_similarity_factors(rng):
    Q, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    U, V = Q[:, :2], Q[:, 2:4]
    assert rp.krzanowski_similarity(U, U) == pytest.approx(1.0)
    assert rp.krzanowski_similarity(U, V) == pytest.approx(0.0, abs=1e-10)
    assert rp.grassmann_distance(U, U) == pytest.approx(0.0, abs=1e-6)
    # chordal distance and Krzanowski factor are related
    W = Q[:, 1:3]
    assert rp.chordal_distance(U, W) ** 2 == pytest.approx(2 * (1 - rp.krzanowski_similarity(U, W)), abs=1e-8)
    lam = np.array([3.0, 1.0])
    assert 0 <= rp.lambda_similarity(U, lam, W, lam) <= 1
    assert rp.eros_similarity(Q, Q) == pytest.approx(1.0)
    assert 0 <= rp.mean_distance_similarity([0, 0], [1, 1], np.eye(2)) <= 1


def test_ppca_and_recursive_pca(rng):
    X = rng.normal(size=(300, 4)) @ np.diag([3, 1, 0.1, 0.1])
    m = rp.PPCAModel(2).fit(X)
    assert m.logpdf(X).shape == (300,)
    assert m.sigma2_ > 0
    r = rp.RecursivePCA(0.98, n_components=2).initialize(X[:50])
    lams = [r.update(x) for x in X[50:]]
    assert all(r.lambda_min <= v <= r.lambda_max or v == r.forgetting for v in lams)
    lam, U = r.model()
    assert U.shape == (4, 2)


def test_dpca_lag_selection():
    X, _, _ = make_dynamic_switching(1, 1, 600, random_state=0)
    assert rp.select_dpca_lag(X, 4) >= 1


def test_spd_distances(rng):
    A = np.cov(rng.normal(size=(50, 3)).T)
    B = np.cov((rng.normal(size=(50, 3)) * [1, 2, 3]).T)
    for f in (rp.log_euclidean_distance, rp.affine_invariant_distance, rp.bures_wasserstein_distance):
        assert f(A, A) == pytest.approx(0, abs=1e-6)
        assert f(A, B) > 0
    assert rp.gaussian_w2_distance([0, 0, 0], A, [1, 0, 0], A) == pytest.approx(1.0, abs=1e-6)
    assert rp.gaussian_jeffreys_divergence([0, 0, 0], A, [0, 0, 0], B) > 0
    assert rp.spd_mean([A, B]).shape == (3, 3)


def test_piecewise_symbolic(rng):
    x = np.sin(np.linspace(0, 6, 120)) + 0.02 * rng.normal(size=120)
    assert rp.paa(x, 6).shape == (6, 1)
    assert rp.inverse_paa(rp.paa(x, 6), 120).shape == (120, 1)
    p = rp.pla(x, 6)
    assert len(p) == 6 and np.mean(np.abs(p.reconstruct()[:, 0] - x)) < 0.15
    assert len(rp.pla(x, max_error=0.01)) >= 2
    assert rp.apca(x, 5).n_segments == 5
    assert len(rp.pip(x, 7)) == 7
    s = rp.SAX(8, 4)
    w = s.transform(x)
    assert len(w) == 8
    i1, i2 = s.to_indices(x), s.to_indices(-x)
    assert s.mindist(i1, i2, 120) <= np.linalg.norm(rp.SAX(1, 2).to_indices(x)) + 50
    sym, pieces, centers = rp.abba(x, 0.2)
    assert len(sym) == len(pieces) and centers.shape[1] == 2
    assert len(rp.sfa(x, 4)) == 4


def test_episodes():
    t = np.linspace(0.5, 2 * np.pi - 0.5, 200)
    e = rp.triangular_episodes(np.sin(t), sigma=0)
    assert rp.episode_string(e) == "ABFCD"
    assert sum(ep.duration for ep in e) == 200
    assert len(rp.size_classes(e)) == len(e)
    X = np.c_[np.sin(t), 2 * np.sin(t)]
    assert rp.episode_string(rp.multivariate_episodes(X, sigma=0)) == "ABFCD"
    assert len(rp.multivariate_episodes(X, "each", sigma=0)) == 2
    assert rp.QTA_SUBSTITUTION.shape == (7, 7) and rp.QTA_SUBSTITUTION[0, 0] == 10


def test_features_and_signature(rng):
    X = rng.normal(size=(100, 2))
    f = rp.extract_features(X)
    assert "x0:mean" in f and "corr:x0-x1" in f
    assert len(rp.FEATURES) == 17
    F = rp.feature_matrix([X, X * 2])
    assert F.shape[0] == 2
    assert 0 <= rp.permutation_entropy(X[:, 0]) <= 1
    s2 = rp.signature_features(X, 2)
    s3 = rp.signature_features(X, 3)
    assert len(s2) == 3 + 9 and len(s3) == 3 + 9 + 27
    # level 1 = total increment; level 2 symmetric part = increments^2 / 2
    inc = np.r_[X[-1] - X[0], 1.0]
    assert np.allclose(s2[:3], inc)
    S2 = s2[3:].reshape(3, 3)
    assert np.allclose(S2 + S2.T, np.outer(inc, inc))
    # reparameterization (time warping) invariance without the time channel
    Y = np.repeat(X, 2, axis=0)
    assert np.allclose(rp.signature_features(X, 2, add_time=False), rp.signature_features(Y, 2, add_time=False))


def test_graphs_images(rng):
    x = rng.normal(size=80)
    G = rp.visibility_graph(x)
    H = rp.horizontal_visibility_graph(x)
    assert H.number_of_edges() <= G.number_of_edges()
    assert all(G.has_edge(i, i + 1) for i in range(79))
    S = rp.six_sigma_visibility_graph(x)
    assert {S.nodes[i]["zone"] for i in S} <= {"A", "B", "C", "OUT"}
    f = rp.graph_features(S)
    assert "degree_asymmetry" in f
    assert set(rp.western_electric_rules(x)) == {"rule1", "rule2", "rule3", "rule4"}
    assert rp.ordinal_partition_network(x).number_of_nodes() <= 6
    assert rp.recurrence_network(x).number_of_nodes() == 80
    assert rp.recurrence_plot(x, percentage=10).shape == (80, 80)
    assert rp.gramian_angular_field(x, "difference").shape == (80, 80)
    assert rp.markov_transition_field(x, 4).shape == (80, 80)
    assert rp.dft_coefficients(x, 4).shape == (1, 4)
    assert rp.haar_dwt(x)[0].shape[0] == 1
    assert rp.chebyshev_coefficients(x, 3).shape == (1, 4)


def test_matrix_profile(rng):
    t = np.arange(400)
    x = np.sin(2 * np.pi * t / 20) + 0.05 * rng.normal(size=400)
    mp, idx = rp.matrix_profile(x, 20)
    assert len(mp) == 381 and np.all(np.abs(idx - np.arange(381)) >= 10)
    i2, d2 = rp.knn_profile(np.c_[x, x], 20, k=3)
    assert i2.shape == (381, 3) and np.all(np.diff(d2, axis=1) >= -1e-9)
    assert 15 <= rp.auto_window(x) <= 25
    X, _, _ = make_correlation_switching(2, 100, random_state=0)
    assert rp.knn_profile(X, 10, 3, normalize=False)[0].shape == (191, 3)
