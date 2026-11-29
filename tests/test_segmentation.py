import numpy as np
import pytest

from mvtsa import segment
from mvtsa import segmentation as sg
from mvtsa.datasets import (
    make_correlation_switching,
    make_dynamic_switching,
    make_energy_process,
    make_piecewise_stationary,
    make_regime_process,
)
from mvtsa.evaluation import change_point_scores


@pytest.fixture(scope="module")
def mean_data():
    return make_piecewise_stationary(4, 150, 3, "mean", random_state=0)


@pytest.fixture(scope="module")
def corr_data():
    return make_correlation_switching(3, 200, random_state=0)


def f1(true, seg, m=10):
    return change_point_scores(true, seg.change_points, m)["f1"]


@pytest.mark.parametrize("cost", ["l2", "l1", "normal", "linear", "kernel", "ar"])
def test_costs_bottomup(mean_data, cost):
    X, cps, _ = mean_data
    seg = sg.BottomUp(cost, n_segments=4, initial_size=10).segment(X)
    assert seg.n_segments == 4
    if cost not in ("ar",):
        assert f1(cps, seg) == 1.0


def test_cost_consistency(rng):
    X = rng.normal(size=(60, 3))
    c = sg.CostPCA(1, "both", scale=False).fit(X)
    l2 = sg.CostL2().fit(X)
    assert c.error(5, 50) == pytest.approx(l2.error(5, 50), rel=1e-8)
    q = sg.CostPCA(1, "Q", scale=False).fit(X).error(0, 60)
    t2 = sg.CostPCA(1, "T2", scale=False).fit(X).error(0, 60)
    assert q + t2 == pytest.approx(l2.error(0, 60), rel=1e-8)
    lin = sg.CostLinear().fit(np.arange(30.0))
    assert lin.error(0, 30) == pytest.approx(0.0, abs=1e-8)
    reg = sg.CostRegression(targets=[0]).fit(np.c_[2 * X[:, 1] - X[:, 2], X[:, 1:]])
    assert reg.error(0, 60) == pytest.approx(0.0, abs=1e-6)
    assert sg.CostKernel(approx="rff").fit(X).error(0, 60) > 0
    with pytest.raises(ValueError):
        sg.get_cost("nope")


def test_search_strategies(mean_data):
    X, cps, _ = mean_data
    for s in (sg.TopDown("l2", n_segments=4), sg.PELT("l2", jump=5), sg.OptimalPartition("l2", n_segments=4, jump=5),
              sg.WindowDiscrepancy("l2", width=40, n_segments=4)):
        assert f1(cps, s.segment(X)) == 1.0, type(s).__name__
    assert len(sg.SlidingWindow("l2", max_error=600).segment(X).change_points) >= 1
    assert sg.SWAB("l2", max_error=600, buffer_size=200, min_size=10).segment(X).n_segments >= 2
    assert sg.TopDown("l2", penalty=100).segment(X).n_segments >= 2
    assert sg.bic_penalty(sg.CostL2().fit(X)) > 0


def test_merge_tree(corr_data):
    X, cps, _ = corr_data
    bu = sg.BottomUp("pca_q", initial_size=10, cost_params={"n_components": 1})
    tree = bu.full_tree(X)
    assert tree.cut(3).tolist() == cps.tolist()
    curve = tree.cost_curve()
    assert curve[1] >= curve[2] >= curve[3]
    pers = tree.persistence()
    top = sorted(pers, key=pers.get, reverse=True)[:2]
    assert sorted(top) == cps.tolist()
    rank = tree.rank()
    assert min(rank.values()) >= 1
    assert len(tree.levels(5)) == 5
    assert tree.segmentation(3).n_segments == 3


def test_pca_family(corr_data):
    X, cps, _ = corr_data
    assert sg.PCASegmenter(3, n_components=1).segment(X).change_points.tolist() == cps.tolist()
    assert f1(cps, sg.KrzanowskiSegmenter(n_segments=3, n_components=1, initial_size=25).segment(X), 25) == 1.0
    r = sg.RecursivePCASegmenter(threshold=0.6, n_components=1, warmup=40).fit(X)
    assert len(r.similarity_) == len(X)
    assert f1(cps, r.segmentation_, 40) >= 0.5
    for s in ("topdown", "optimal"):
        assert sg.PCASegmenter(3, n_components=1, search=s).segment(X).n_segments == 3
    models = sg.pca_segment_models(X, r.segmentation_, 1)
    assert len(models) == r.segmentation_.n_segments


def test_dpca_beats_pca_on_dynamics():
    Y, cps, _ = make_dynamic_switching(2, 3, 300, random_state=1)
    d = sg.DPCASegmenter(3, lags=2, n_components=5).segment(Y)
    p = sg.PCASegmenter(3, n_components=1).segment(Y)
    assert f1(cps, d, 15) == 1.0
    assert f1(cps, d, 15) > f1(cps, p, 15)
    a = sg.DPCASegmenter(3, lags="auto", n_components=0.99)
    a.segment(make_dynamic_switching(1, 3, 300, random_state=0)[0])
    assert a.lags_ >= 1


def test_fuzzy_segmentation(corr_data):
    X, cps, _ = corr_data
    g = sg.GGSegmenter(6, n_components=1).fit(X)
    seg = g.segmentation_
    assert seg.memberships.shape[0] == len(X)
    assert np.allclose(seg.memberships.sum(1), 1)
    assert f1(cps, seg, 10) == 1.0
    assert g.merge_history_[0] == 6
    lab = sg.monotone_labels(np.array([[0.9, 0.1], [0.4, 0.6], [0.6, 0.4], [0.1, 0.9]]))
    assert np.all(np.diff(lab) >= 0)


def test_fisher_segmentation(rng):
    u = np.r_[np.zeros(100), rng.normal(size=100), np.zeros(100)]
    S = np.column_stack([u, 0.1 * np.ones(300)])
    fs = sg.FisherSegmenter(n_segments=3, window=20).fit(S)
    assert f1([100, 200], fs.segmentation_, 15) == 1.0
    assert fs.ranking_.iloc[0]["start"] in (100, 90, 110) or fs.ranking_.iloc[0]["stop"] - fs.ranking_.iloc[0]["start"] > 50
    assert sg.FisherSegmenter("eigen", n_segments=2, initial_size=20).fit(S).segmentation_.n_segments == 2
    assert sg.FisherSegmenter(segmentation="paa", n_segments=3).fit(S).segmentation_.n_segments == 3
    F = sg.fisher_information(S, 100, 200)
    crit = sg.oed_criteria(F)
    assert set(crit) == {"logD", "E", "Emin", "A"}
    assert len(sg.criterion_series(S, 20, "logD")) == 300
    y = np.zeros(50)
    Sa = sg.arx_sensitivities(rng.normal(size=50), y, 2, 1)
    assert Sa.shape == (50, 3)
    Sf = sg.finite_difference_sensitivities(lambda p: np.c_[p[0] * np.arange(10.0)], [2.0])
    assert np.allclose(Sf[:, 0, 0], 2.0 * np.arange(10.0), atol=1e-3)


def test_probabilistic_and_profiles(mean_data):
    X, cps, _ = mean_data
    b = sg.BOCPD(hazard=150).fit(X)
    assert b.run_length_posterior_.shape[0] == len(X)
    assert f1(cps, b.segmentation_, 10) >= 0.6
    assert sg.BOCPD(model="diag").segment(X).n_segments >= 2
    h = sg.GaussianHMMSegmenter(4).fit(X)
    assert f1(cps, h.segmentation_, 5) == 1.0
    assert len(h.predict(X)) == len(X)
    assert sg.GaussianHMMSegmenter("bic", max_states=5, covariance="diag").fit(X).n_states_ >= 3
    assert f1(cps, sg.ClaSPSegmenter(width=20, normalize=False).segment(X), 25) >= 0.6
    t = np.arange(1500)
    y = np.r_[np.sin(2 * np.pi * t[:500] / 25), np.sign(np.sin(2 * np.pi * t[500:1000] / 25)),
              np.sin(2 * np.pi * t[1000:] / 25) ** 3] + 0.1 * np.random.default_rng(0).normal(size=1500)
    assert f1([500, 1000], sg.ClaSPSegmenter().segment(y), 25) == 1.0
    assert f1([500, 1000], sg.FLUSSSegmenter(n_segments=3).segment(y), 25) == 1.0
    p = sg.clasp_profile(y, 25)
    assert 0 <= p.min() and p.max() <= 1


def test_states():
    R, cps, st = make_regime_process(3, 8, 150, random_state=1)
    from mvtsa.evaluation import evaluate_segmentation

    s = sg.StateSegmenter(n_states=3).segment(R)
    ev = evaluate_segmentation(cps, s, len(R), 10, true_states=st)
    assert ev["f1"] >= 0.85 and ev["state_ari"] >= 0.8
    s2 = sg.SparseGaussianStateSegmenter(3, window=2, beta=40).segment(R)
    assert evaluate_segmentation(cps, s2, len(R), 10, true_states=st)["state_ari"] >= 0.8
    h = sg.GaussianHMMSegmenter(3, sticky=10, min_duration=10).segment(R)
    assert evaluate_segmentation(cps, h, len(R), 10)["f1"] >= 0.85


def test_predictive_consensus_online(mean_data):
    X, cps, _ = mean_data
    assert f1(cps, sg.PredictiveSegmenter(n_segments=4, initial_size=30).segment(X)) == 1.0
    assert f1(cps, sg.PredictiveSegmenter("regression", n_segments=4, initial_size=30).segment(X)) >= 0.6
    cons = sg.ConsensusSegmenter([sg.BottomUp("l2", n_segments=4), sg.PELT("l2", jump=5),
                                  sg.TopDown("normal", n_segments=4)])
    seg = cons.segment(X)
    assert f1(cps, seg) == 1.0 and cons.agreement_.max() <= 1.0
    assert sg.boundary_agreement([[10], [12]], 30, 2.0).max() > 0.5
    st = sg.StreamSegmenter(sg.PELT("l2", jump=5), window=300, step=50)
    assert f1(cps, st.segment(X)) >= 0.6
    assert sg.CUSUMDetector(h=30).segment(X).n_segments >= 2
    r = sg.RecursivePCASegmenter(n_components=1, warmup=30, scale=(X.mean(0), X.std(0)))
    flags = [r.partial_fit(x) for x in X]
    assert any(flags) == bool(r.change_points_)


def test_neighbor_and_graph_bottomup(mean_data):
    import networkx as nx

    X, cps, _ = mean_data

    def diss(Z, a, b):
        return float(np.linalg.norm(Z[slice(*a)].mean(0) - Z[slice(*b)].mean(0)))

    s = sg.NeighborMergeSegmenter(diss, n_segments=4, initial_size=15).segment(X)
    assert f1(cps, s, 15) == 1.0
    G = nx.grid_2d_graph(6, 6)
    F = np.array([[1.0 if v[0] < 3 else 0.0] for v in G.nodes])
    lab = sg.GraphBottomUp(2).fit(G, F).labels_
    assert len(set(lab)) == 2


def test_regression_cost_energy():
    X, cps, _ = make_energy_process(4, 250, random_state=0)
    seg = sg.BottomUp(sg.CostRegression(targets=[0]), n_segments=4, initial_size=20).segment(X)
    assert f1(cps, seg, 25) >= 0.6


def test_selection(mean_data):
    X, cps, _ = mean_data
    n, info = sg.select_n_segments(X, "l2", "knee")
    assert n in (3, 4) and "relative_reduction" in info
    assert sg.select_n_segments(X, "l2", "rr", rr_threshold=0.05)[0] == 4
    assert sg.select_n_segments(X, "l2", "bic")[0] >= 3
    assert sg.select_n_segments(X, "l2", "persistence")[0] >= 2
    res = sg.permutation_test_segments(X[::3], "l2", max_segments=5, n_permutations=19, random_state=0)
    assert res["n_segments"] >= 2
    curve = sg.cost_curve(X, "l2", 6)
    rr = sg.relative_reduction(curve)
    assert set(rr) == set(range(2, 7))
    assert sg.knee_point([1, 2, 3, 4], [10, 2, 1.5, 1.2]) == 2
    path = sg.penalty_path(X, "l2")
    assert min(path.values()) <= 3 <= max(path.values())


def test_segment_function(mean_data):
    X, _, _ = mean_data
    assert segment(X, "pelt").n_segments >= 2
    with pytest.raises(ValueError):
        segment(X, "nonexistent")


def test_profiles_are_centred_and_lag_selection():
    t = np.arange(900)
    x = np.r_[np.sin(2 * np.pi * t[:450] / 30), 2 * (t[450:] % 30) / 30 - 1]
    c = sg.ClaSPSegmenter(width=30, n_segments=2).segment(x).change_points[0]
    u = sg.ClaSPSegmenter(width=30, n_segments=2, center=False).segment(x).change_points[0]
    assert abs(c - 450) <= 20 and c - u == 15
    from mvtsa.representation import select_dpca_lag

    Y2, _, _ = make_dynamic_switching(2, 3, 300, random_state=3)
    assert select_dpca_lag(Y2[:300]) == 2
    assert select_dpca_lag(Y2[:300], method="ku") >= 0


def test_merge_persistence_scale():
    X, cps, _ = make_correlation_switching(4, 120, random_state=7)
    tree = sg.BottomUp("pca", initial_size=10, cost_params={"n_components": 1}).full_tree(X)
    pers = tree.persistence()
    top = sorted(pers, key=pers.get, reverse=True)[:3]
    assert sorted(top) == sorted(cps.tolist())
    assert set(tree.persistence(scale="rank")) == set(pers)


def test_pca_cost_default_keeps_a_residual():
    """A variance fraction that resolves to every component must not make the
    Q cost vanish: the default bottom-up PCA segmentation finds the changes."""
    import mvtsa as mv
    from mvtsa import segmentation as sg
    from mvtsa.segmentation.costs import CostPCA

    X, cps, _ = mv.datasets.make_correlation_switching(n_segments=4, length=150, random_state=0)
    cost = CostPCA().fit(X)
    assert cost.p_ == X.shape[1] - 1
    found = sg.BottomUp("pca", n_segments=4).segment(X).change_points
    assert np.all(np.abs(np.asarray(found) - np.asarray(cps)) <= 10)

