import json

import numpy as np
import pytest

from mvtsa import io, mlops, viz
from mvtsa import segmentation as sg
from mvtsa.datasets import (
    load_basic_motions,
    load_gunpoint,
    load_japanese_vowels,
    make_cbf,
    make_correlation_switching,
    make_regime_process,
    make_signatures,
    simulate_mma_cstr,
    simulate_ph_cstr,
)


def test_config_roundtrip(tmp_path):
    obj = sg.PCASegmenter(n_segments=4, n_components=2)
    cfg = mlops.to_config(obj)
    back = mlops.from_config(cfg)
    assert isinstance(back, sg.PCASegmenter) and back.n_segments == 4
    nested = sg.ConsensusSegmenter([sg.BottomUp("l2", n_segments=3), sg.PELT("l2")])
    back2 = mlops.from_config(json.loads(json.dumps(mlops.to_config(nested))))
    assert len(back2.segmenters) == 2 and isinstance(back2.segmenters[1], sg.PELT)
    p = mlops.save_config(obj, tmp_path / "c.json")
    assert mlops.load_config(p)["class"].endswith("PCASegmenter")
    p2 = mlops.save_config(obj, tmp_path / "c.yaml")
    assert mlops.load_config(p2)["params"]["n_segments"] == 4


def test_pipeline_registry_tracking(tmp_path):
    X, cps, st = make_regime_process(3, 6, 120, random_state=0)
    pipe = mlops.AnalysisPipeline(sg.BottomUp("normal", n_segments=6, initial_size=12), n_regimes=3).fit(X)
    seg = pipe.predict(X)
    assert seg.labels is not None and seg.labels.max() < 3
    assert len(pipe.fit_predict(X)) == len(X)
    assert pipe.score_samples(X).shape == (len(X),)
    with pytest.raises(RuntimeError):
        mlops.AnalysisPipeline().predict(X)
    path = mlops.save_model(pipe, tmp_path / "m", data=X, metrics={"f1": 0.9})
    loaded = mlops.load_model(path)
    assert np.array_equal(loaded.predict(X).change_points, seg.change_points)
    with pytest.raises(FileExistsError):
        mlops.save_model(pipe, path)
    (path / "model.joblib").write_bytes(b"corrupted")
    with pytest.raises(ValueError):
        mlops.load_model(path)
    reg = mlops.ModelRegistry(tmp_path / "reg")
    assert reg.register("p", pipe, metrics={"f1": 0.8}) == 1
    assert reg.register("p", pipe, metrics={"f1": 0.9}) == 2
    reg.promote("p", 2)
    assert reg.latest("p", "production")["version"] == 2
    assert isinstance(reg.load("p", stage="production"), mlops.AnalysisPipeline)
    assert len(reg.list()) == 2
    tr = mlops.ExperimentTracker(tmp_path / "runs", "exp", use_mlflow=False)
    with tr.start_run("r1") as run:
        run.log_params({"a": 1, "obj": object()})
        run.log_metrics({"f1": 0.5})
        import matplotlib.pyplot as plt

        fig, _ = plt.subplots()
        run.log_figure(fig, "f.png")
        run.log_model(pipe)
    df = tr.runs()
    assert df.loc[0, "metric.f1"] == 0.5
    assert mlops.data_fingerprint(X) == mlops.data_fingerprint(X.copy())


def test_contract_drift_card(tmp_path):
    X, _, _ = make_correlation_switching(2, 300, random_state=0)
    ref, new_same, = X[:300], X[:300] + 0.001
    c = mlops.DataContract.infer(ref)
    assert c.check(new_same)["valid"]
    bad = ref.copy()
    bad[0, 0] = 1e6
    assert not c.check(bad)["valid"]
    assert not c.check(np.c_[ref, ref])["valid"]
    mon = mlops.DriftMonitor(n_components=1, segmenter=sg.PELT("l2")).fit(ref)
    same = mon.update(ref[:150])
    changed = mon.update(X[300:])
    assert not same["drift"] and changed["drift"]
    assert changed["similarity"] < same["similarity"]
    assert len(mon.report()) == 2
    assert mlops.population_stability_index(ref[:, 0], ref[:, 0]) < 0.01
    card = mlops.model_card(sg.PCASegmenter(3), "demo", metrics={"f1": 1.0}, path=tmp_path / "card.md")
    assert "# Model card: demo" in card and (tmp_path / "card.md").exists()


def test_io_roundtrips(tmp_path):
    import pandas as pd

    X, cps, _ = make_correlation_switching(2, 50, random_state=0)
    seg = sg.PELT("l2").segment(X)
    df = io.to_dataframe(X, segmentation=seg.with_labels(np.arange(seg.n_segments)))
    assert {"segment", "state"} <= set(df.columns)
    A, names = io.from_dataframe(df.drop(columns=["segment", "state"]))
    assert A.shape == X.shape
    io.save_segmentation(seg, tmp_path / "s.json")
    assert io.load_segmentation(tmp_path / "s.json").change_points.tolist() == seg.change_points.tolist()
    long = pd.DataFrame({"id": [0, 0, 1, 1, 1], "t": [1, 0, 0, 2, 1], "v": [2.0, 1, 5, 7, 6], "y": ["a", "a", "b", "b", "b"]})
    coll, lab, ids = io.collection_from_long(long, "id", "t", label_column="y")
    assert coll[0].ravel().tolist() == [1.0, 2.0] and lab.tolist() == ["a", "b"]
    A3 = io.to_numpy3d(coll)
    assert A3.shape == (2, 3, 1) and np.isnan(A3[0, 2, 0])
    assert [len(x) for x in io.from_numpy3d(A3)] == [2, 3]
    assert io.to_numpy3d(coll, "NCT", length=4).shape == (2, 1, 4)
    assert io.from_ruptures([5, 10]).change_points.tolist() == [5]
    assert io.to_ruptures(seg)[-1] == len(X)
    from mvtsa.representation import triangular_episodes

    seqs = io.to_spmviz([triangular_episodes(np.sin(np.linspace(0.5, 5.7, 100)), sigma=0)])
    assert len(seqs) == 1


def test_cli(tmp_path, capsys):
    import pandas as pd

    from mvtsa.cli import main

    X, cps, _ = make_correlation_switching(3, 100, random_state=0)
    pd.DataFrame(X, columns=["a", "b", "c"]).to_csv(tmp_path / "x.csv", index=False)
    assert main(["segment", str(tmp_path / "x.csv"), "--method", "pca", "--param", "n_segments=3",
                 "--param", "n_components=1", "--out", str(tmp_path / "s.json"), "--plot", str(tmp_path / "s.png")]) == 0
    assert json.loads((tmp_path / "s.json").read_text())["change_points"] == cps.tolist()
    (tmp_path / "coll").mkdir()
    for k, x in enumerate(make_cbf(2, random_state=0)[0][:4]):
        pd.DataFrame(x, columns=["v"]).to_csv(tmp_path / "coll" / f"{k}.csv", index=False)
    assert main(["distances", str(tmp_path / "coll"), "--out", str(tmp_path / "D.npy")]) == 0
    assert np.load(tmp_path / "D.npy").shape == (4, 4)
    pd.DataFrame(X[:100]).to_csv(tmp_path / "ref.csv", index=False)
    pd.DataFrame(X[200:]).to_csv(tmp_path / "new.csv", index=False)
    assert main(["monitor", str(tmp_path / "ref.csv"), str(tmp_path / "new.csv")]) in (0, 1)
    assert main(["info"]) == 0


def test_datasets():
    X, y = load_basic_motions()
    assert len(X) == 80 and X[0].shape == (100, 6) and len(set(y)) == 4
    assert len(load_basic_motions("train")[0]) == 40
    J, yj = load_japanese_vowels()
    assert len(J) == 640 and J[0].shape[1] == 12 and min(len(x) for x in J) >= 7
    G, yg = load_gunpoint()
    assert len(G) == 200 and set(yg) == {1, 2}
    with pytest.raises(ValueError):
        load_gunpoint("dev")
    ph = simulate_ph_cstr(T=300, random_state=0)
    assert ph.shape == (300, 2) and 2 < ph[:, 1].mean() < 12
    y_mma = simulate_mma_cstr(np.full(10, 0.016783))
    assert abs(y_mma[-1] - 25000.5) < 5
    data, lab = make_signatures(2, 3, random_state=0)
    assert len(data) == 6 and data[0].shape[1] == 5


def test_viz_smoke():
    from mvtsa import explain
    from mvtsa.evaluation import friedman_nemenyi, segmentation_stability
    from mvtsa.representation import PCAModel, pla, six_sigma_visibility_graph, triangular_episodes
    from mvtsa.warping import CBDTW, dtw_path, soft_dtw_alignment

    X, cps, _ = make_correlation_switching(3, 100, random_state=0)
    seg = sg.PCASegmenter(3, n_components=1).segment(X)
    viz.plot_series(X)
    viz.plot_segmentation(X, seg, truth=cps, fit="mean")
    viz.plot_segmentation(np.c_[X, X], seg, stacked=True, fit="linear")
    g = sg.GGSegmenter(3, n_components=1, merge=False).segment(X)
    viz.plot_fuzzy_segmentation(X, g)
    viz.plot_states(seg.with_labels([0, 1, 0]))
    b = sg.BOCPD().fit(X)
    viz.plot_profile(b.change_probability_, b.change_points_)
    viz.plot_run_length(b, max_run=100)
    tree = sg.BottomUp("pca_q", initial_size=10, cost_params={"n_components": 1}).full_tree(X)
    viz.plot_cost_curve({c: v for c, v in tree.cost_curve().items() if c < 10}, selected=3)
    viz.plot_segmentogram(tree, 8)
    cons = sg.ConsensusSegmenter([sg.BottomUp("l2", n_segments=3), sg.PELT("l2")]).fit(X)
    viz.plot_boundary_agreement(cons.agreement_, cons.members_, cons.segmentation_)
    viz.plot_pca_statistics(X, PCAModel(1).fit(X[:100]), segmentation=seg)
    viz.plot_segment_loadings(X, seg)
    viz.plot_contributions(explain.boundary_contributions(X, seg, "all"))
    R, _, _ = make_regime_process(3, 6, 100, random_state=0)
    ss = sg.StateSegmenter(n_states=3).segment(R)
    viz.plot_transition_graph(explain.transition_graph(ss))
    a, bb = np.sin(np.linspace(0, 6, 60)), np.sin(np.linspace(0.3, 6.3, 50))
    r = dtw_path(a, bb)
    viz.plot_alignment(a, bb, r.path)
    viz.plot_cost_matrix(a, bb, r.path)
    viz.plot_alignment_uncertainty(soft_dtw_alignment(a, bb, 0.1)[1], r.path)
    viz.plot_warping_function([r.path], ["dtw"])
    data, lab = make_signatures(2, 3, random_state=0)
    m = CBDTW(6, 2).fit(data)
    viz.plot_segment_alignment(data[0], data[1], m.models_[0], m.models_[1], m.path(0, 1))
    C, y = make_cbf(4, random_state=0)
    viz.plot_average(C[:4], C[0])
    from mvtsa.clustering import FuzzyCMedoids, HierarchicalClustering
    from mvtsa.distances import pairwise_distances

    D = pairwise_distances(C, metric="dtw")
    h = HierarchicalClustering(3, metric="precomputed").fit(D)
    viz.plot_dendrogram(h.linkage_matrix_, y)
    viz.plot_cluster_prototypes(C, h.labels_)
    viz.plot_distance_matrix(D, y, order="label")
    viz.plot_distance_matrix(D)
    for meth in ("sammon", "mds", "tsne"):
        viz.plot_embedding(D, y, meth)
    Ysam, stress = viz.sammon(D)
    assert Ysam.shape == (len(C), 2) and stress < 0.5
    f = FuzzyCMedoids(3, metric="precomputed", random_state=0).fit(D)
    Yf, Zf = viz.fuzzy_sammon(D, f.memberships_, f.medoid_indices_, max_iter=20)
    assert Zf.shape == (3, 2)
    x = np.sin(np.linspace(0, 6, 120))
    viz.plot_pla(x, pla(x, 5))
    viz.plot_sax(x)
    viz.plot_episodes(x, triangular_episodes(x))
    from mvtsa.representation import recurrence_plot

    viz.plot_recurrence(recurrence_plot(x, percentage=10))
    viz.plot_visibility_graph(x[:60], six_sigma_visibility_graph(x[:60]))
    import pandas as pd

    scores = pd.DataFrame({"a": [0.9, 0.8, 0.95], "b": [0.7, 0.6, 0.8], "c": [0.5, 0.55, 0.6]})
    fn = friedman_nemenyi(scores)
    viz.plot_critical_difference(fn["ranks"], fn["critical_difference"])
    viz.plot_precision_recall({"dtw": np.array([1.0, 0.8, 0.7])})
    viz.plot_metric_heatmap(scores)
    viz.plot_stability(segmentation_stability(sg.BottomUp("l2", n_segments=3), X, n_runs=3, random_state=0))
    viz.segmentation_dashboard(X, seg, tree=tree)
    viz.segmentation_dashboard(X, sg.Segmentation([], len(X)))
