import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score as ari

from mvtsa import clustering as cl
from mvtsa.datasets import make_cbf, make_motion_collection, make_regime_process
from mvtsa.distances import pairwise_distances


@pytest.fixture(scope="module")
def cbf():
    X, y = make_cbf(8, random_state=0)
    return X, y, pairwise_distances(X, metric="dtw")


def test_distance_based(cbf):
    X, y, D = cbf
    assert ari(y, cl.KMedoids(3, "precomputed").fit_predict(D)) > 0.8
    h = cl.HierarchicalClustering(3, metric="precomputed").fit(D)
    assert ari(y, h.labels_) > 0.6 and h.linkage_matrix_.shape == (len(X) - 1, 4)
    assert len(set(cl.HierarchicalClustering(None, distance_threshold=1e9, metric="precomputed").fit_predict(D))) == 1
    assert ari(y, cl.SpectralClustering(3, metric="precomputed").fit_predict(D)) > 0.5
    f = cl.FuzzyCMedoids(3, metric="precomputed", random_state=0).fit(D)
    assert np.allclose(f.memberships_.sum(1), 1) and ari(y, f.labels_) > 0.8
    assert len(cl.DensityClustering("dbscan", metric="precomputed").fit_predict(D)) == len(X)
    assert len(cl.DensityClustering("hdbscan", metric="precomputed").fit_predict(D)) == len(X)
    with pytest.raises(ValueError):
        cl.KMedoids(3, "precomputed").fit(np.zeros((3, 4)))


def test_prototype_based(cbf):
    X, y, _ = cbf
    assert len(cl.TimeSeriesKMeans(3, random_state=0).fit_predict(X)) == len(X)
    km = cl.TimeSeriesKMeans(3, "dtw", max_iter=3, n_init=1, random_state=0).fit(X)
    assert len(km.cluster_centers_) == 3 and len(km.predict(X[:3])) == 3
    ks = cl.KShape(3, random_state=0).fit(X)
    assert len(ks.cluster_centers_) == 3 and ari(y, ks.labels_) > 0.3


def test_feature_consensus_segments_trajectories(cbf):
    X, y, D = cbf
    assert len(cl.FeatureClustering().fit_predict(X)) == len(X)
    assert len(cl.FeatureClustering(features="signature").fit_predict(X)) == len(X)
    assert len(cl.FeatureClustering(features=lambda x: [x.mean(), x.std()]).fit_predict(X)) == len(X)
    cons = cl.ConsensusClustering([cl.KMedoids(3, "dtw"), cl.HierarchicalClustering(3, metric="dtw")], 3).fit(X)
    assert ari(y, cons.labels_) > 0.8
    M = cl.coassociation_matrix([[0, 0, 1], [0, 1, 1]])
    assert M[0, 1] == 0.5 and M[0, 0] == 1
    runs = [make_regime_process(3, 4, 100, random_state=s)[0] for s in range(2)]
    sc = cl.SegmentClustering(n_clusters=3).fit(runs)
    assert len(sc.segmentations_) == 2 and len(sc.labels_) == len(sc.segment_index_)
    rng = np.random.default_rng(0)
    P = np.concatenate([np.cumsum(rng.normal(0, 0.1, (8, 40, 2)), 1) + c for c in ([0, 0], [6, 6])])
    assert ari([0] * 8 + [1] * 8, cl.TrajectoryClustering(k=4).fit_predict(P)) == 1.0
    tc = cl.TrajectoryClustering("trajectory", window=20).fit(P)
    assert len(tc.labels_window_) == 2
    assert cl.neighborhood_preservation(P, 3).shape == (16, 16)


def test_motion():
    M, y = make_motion_collection(6, random_state=0)
    assert ari(y, cl.KMedoids(4, "dtw").fit_predict(M)) > 0.6
