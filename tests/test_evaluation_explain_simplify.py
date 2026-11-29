import numpy as np
import pandas as pd
import pytest

from mvtsa import Segmentation, explain, simplify
from mvtsa import evaluation as ev
from mvtsa.clustering import KMedoids
from mvtsa.datasets import make_cbf, make_piecewise_stationary, make_regime_process
from mvtsa.distances import pairwise_distances
from mvtsa.segmentation import PELT, BottomUp, StateSegmenter


def test_change_point_metrics():
    s = ev.change_point_scores([100, 200], [102, 250], margin=5)
    assert s["tp"] == 1 and s["precision"] == 0.5 and s["recall"] == 0.5
    assert ev.change_point_scores([], [])["f1"] == 1.0
    assert ev.change_point_scores([10], [])["f1"] == 0.0
    assert ev.f1_score_cp([10, 20], [10, 20]) == 1.0
    assert ev.covering([50], [50], 100) == 1.0
    assert 0 < ev.covering([50], [60], 100) < 1
    assert ev.covering(Segmentation([50], 100), Segmentation([], 100)) == pytest.approx(0.5)
    assert ev.hausdorff([10, 50], [12, 40]) == 10
    assert ev.hausdorff([], []) == 0 and np.isinf(ev.hausdorff([1], []))
    assert ev.annotation_error([1, 2, 3], [5]) == 2
    assert ev.mean_boundary_error([10, 50], [12, 40]) == 6
    st = ev.state_scores([0, 0, 1, 1], [1, 1, 0, 0])
    assert st["ari"] == 1.0
    r = ev.evaluate_segmentation([100, 200], Segmentation([100, 200], 300, labels=[0, 1, 0]), true_states=[0, 1, 0])
    assert r["f1"] == 1 and r["state_ari"] == 1 and r["covering"] == 1


def test_clustering_retrieval_metrics():
    X, y = make_cbf(6, random_state=0)
    D = pairwise_distances(X, metric="dtw")
    lab = KMedoids(3, "precomputed").fit_predict(D)
    sc = ev.clustering_scores(y, lab)
    assert set(sc) == {"ari", "ami", "nmi", "purity", "accuracy"}
    assert ev.purity([0, 0, 1], [1, 1, 0]) == 1.0 and ev.matched_accuracy([0, 0, 1], [1, 1, 0]) == 1.0
    assert -1 <= ev.silhouette(D, lab) <= 1 and ev.silhouette(D, np.zeros(len(y))) == 0
    assert ev.dunn_index(D, lab) > 0
    U = np.array([[0.9, 0.1], [0.5, 0.5]])
    assert ev.partition_coefficient(U) == pytest.approx((0.82 + 0.5) / 2)
    assert ev.partition_entropy(U) > 0
    assert ev.knn_accuracy(D, y) > 0.8 and ev.knn_accuracy(D, y, k=3) > 0.7
    pr = ev.precision_recall_curve_knn(D, y, 4)
    assert len(pr) == 4 and np.all(pr <= 1)
    perfect = np.where(np.equal.outer(y, y), 0.0, 1.0)
    assert np.allclose(ev.precision_recall_curve_knn(perfect, y, 3), 1.0)
    assert ev.mean_average_precision(perfect, y) == pytest.approx(1.0)


def test_stability_sensitivity_statistics():
    X, cps, _ = make_piecewise_stationary(3, 120, 2, random_state=0)
    r = ev.segmentation_stability(BottomUp("l2", n_segments=3), X, n_runs=8, random_state=0)
    assert r["stability"] > 0.7 and len(r["frequency"]) == len(X)
    cs = ev.clustering_stability(KMedoids(3, "dtw"), make_cbf(6, random_state=0)[0], n_runs=4, random_state=0)
    assert 0 <= cs <= 1
    sens = ev.sensitivity(lambda penalty: PELT("l2", penalty=penalty), "penalty", [10, 1000, 1e6], X)
    assert sens[0]["n_segments"] >= sens[-1]["n_segments"]
    scores = pd.DataFrame({"a": [0.9, 0.8, 0.95, 0.85], "b": [0.7, 0.6, 0.8, 0.65], "c": [0.5, 0.55, 0.6, 0.5]})
    fn = ev.friedman_nemenyi(scores)
    assert fn["ranks"].index[0] == "a" and fn["critical_difference"] > 0
    wh = ev.wilcoxon_holm(scores)
    assert set(wh.columns) >= {"p_value", "p_holm", "significant"}


def test_benchmark_and_grid_search():
    data = {f"s{k}": make_piecewise_stationary(3, 100, 2, random_state=k)[:2] for k in range(2)}
    b = ev.Benchmark({"bu": lambda: BottomUp("l2", n_segments=3), "bad": lambda: BottomUp("nope")}, data)
    res = b.run()
    assert "error" in res.columns and res.loc[res.method == "bu", "f1"].min() == 1.0
    piv = b.pivot("covering")
    assert piv.shape == (2, 2)
    Xc, y = make_cbf(4, random_state=0)
    bc = ev.Benchmark({"km": lambda: KMedoids(3, "dtw")}, {"cbf": (Xc, y)}, task="clustering").run()
    assert "ari" in bc.columns
    best, df = ev.grid_search_segmenter(lambda n_segments: BottomUp("l2", n_segments=n_segments), {"n_segments": [2, 3, 4]},
                                        list(data.values()))
    assert best["n_segments"] == 3 and len(df) == 3
    X = data["s0"][0]
    best2, _ = ev.grid_search_segmenter(lambda penalty: PELT("l2", penalty=penalty), {"penalty": [20.0, 200.0]}, X,
                                        criterion="stability", stability_runs=4)
    assert best2["penalty"] in (20.0, 200.0)


def test_explain_and_simplify():
    R, cps, st = make_regime_process(3, 6, 120, random_state=0)
    seg = StateSegmenter(n_states=3).segment(R)
    con = explain.boundary_contributions(R, seg, "all")
    assert np.allclose(con.sum(1), 1) and len(con) == len(seg.change_points)
    for k in ("mean", "variance", "correlation"):
        assert explain.boundary_contributions(R, seg, k, window=20).shape[1] == R.shape[1]
    d = explain.describe_segments(R, seg)
    assert len(d) == seg.n_segments and "state" in d.columns
    e = explain.explain_states(R, seg, max_depth=3)
    assert e["accuracy"] > 0.8 and "x0" in e["rules"] or "x1" in e["rules"]
    G = explain.transition_graph(seg)
    assert all(abs(sum(G.edges[a, b]["probability"] for b in G.successors(a)) - 1) < 1e-9 for a in G if G.out_degree(a))
    with pytest.raises(ValueError):
        explain.transition_graph(Segmentation([5], 10))
    assert simplify.smooth_states([0, 0, 0, 1, 0, 0, 2, 2, 2], 2).tolist() == [0, 0, 0, 0, 0, 0, 2, 2, 2]
    s = simplify.merge_short_segments(Segmentation([5, 6, 50], 100), 10, R[:100])
    assert s.lengths.min() >= 10
    assert simplify.merge_short_segments(Segmentation([5, 6, 50], 100), 10).lengths.min() >= 10
    X, cps2, _ = make_piecewise_stationary(3, 100, 2, random_state=0)
    p = simplify.prune_change_points(Segmentation([50, 100, 150, 200], 300), X)
    assert set(p.change_points) <= {50, 100, 150, 200} and 100 in p.change_points
    tree = BottomUp("l2", initial_size=5).full_tree(X)
    assert simplify.reduce_segments(tree, 0.8).n_segments == 3
    x = np.sin(np.linspace(0, 6, 200))
    sp = simplify.simplify_pla(x, 1e-3)
    rep = simplify.compression_report(x, sp)
    assert rep["compression_ratio"] > 1 and rep["rmse"] < 0.05
    from mvtsa.representation import PCAModel

    m = PCAModel(None).fit(R)
    assert simplify.reduce_components(m, 0.8).n_components_ <= R.shape[1]
    D = pairwise_distances(make_cbf(4, random_state=0)[0], metric="euclidean")
    idx = simplify.select_prototypes(D, make_cbf(4, random_state=0)[1], 2)
    assert len(idx) == 6
