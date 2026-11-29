import numpy as np
import pytest

from mvtsa import Segmentation, as_collection, as_series
from mvtsa import preprocessing as pp


def test_as_series_and_collection():
    assert as_series([1, 2, 3]).shape == (3, 1)
    with pytest.raises(ValueError):
        as_series(np.zeros((2, 2, 2)))
    with pytest.raises(ValueError):
        as_series([1.0, np.nan])
    C = as_collection([np.zeros(5), np.zeros(7)])
    assert [x.shape for x in C] == [(5, 1), (7, 1)]
    assert len(as_collection(np.zeros((3, 10, 2)))) == 3
    with pytest.raises(ValueError):
        as_collection([np.zeros((5, 2)), np.zeros((5, 3))])


def test_segmentation_roundtrips():
    s = Segmentation([3, 7, 7, 0, 10, 12], 10, meta={"method": "x"})
    assert s.change_points.tolist() == [3, 7]
    assert s.segments == [(0, 3), (3, 7), (7, 10)]
    assert s.lengths.tolist() == [3, 4, 3]
    r = Segmentation.from_labels([0, 0, 1, 1, 0])
    assert r.labels.tolist() == [0, 1, 0]
    assert r.to_labels(states=True).tolist() == [0, 0, 1, 1, 0]
    assert Segmentation.from_ruptures(s.to_ruptures()).change_points.tolist() == [3, 7]
    d = s.to_dict()
    assert Segmentation.from_dict(d).change_points.tolist() == [3, 7]
    assert s.shift(2).change_points.tolist() == [5, 9]
    df = s.to_frame(np.arange(10.0))
    assert list(df["length"]) == [3, 4, 3]
    with pytest.raises(ValueError):
        Segmentation([3], 10, labels=[0])


def test_normalizations(rng):
    X = rng.normal(5, 3, size=(100, 3))
    Z = pp.zscore(X)
    assert np.allclose(Z.mean(0), 0) and np.allclose(Z.std(0), 1)
    assert np.allclose(pp.minmax(X).min(0), 0)
    assert pp.robust_scale(X).shape == X.shape
    s = pp.Standardizer().fit(X)
    assert np.allclose(s.inverse_transform(s.transform(X)), X)
    assert np.allclose(pp.zscore(np.ones(5)), 0)


def test_resample_fill_smooth(rng):
    x = np.sin(np.linspace(0, 3, 50))
    assert pp.resample(x, 80).shape == (80, 1)
    R = pp.resample_collection([x, x[:30]], "max")
    assert R.shape == (2, 50, 1)
    y = x.copy()
    y[[3, 10, 11]] = np.nan
    f = pp.fill_missing(y)
    assert np.isfinite(f).all() and abs(f[10, 0] - x[10]) < 0.05
    assert np.isfinite(pp.fill_missing(y, "ffill")).all()
    for m in ("savgol", "gaussian", "moving"):
        assert pp.smooth(x + rng.normal(0, 0.1, 50), m).shape == (50, 1)
    assert pp.derivative(x, 2).shape == (50, 1)
    assert pp.keogh_derivative(x).shape == (50, 1)


def test_dynamize_embedding_kalman(rng):
    D = pp.dynamize(np.arange(10.0), 2)
    assert D.shape == (8, 3) and D[0].tolist() == [2.0, 1.0, 0.0]
    E = pp.delay_embedding(np.arange(10.0), 3, 2)
    assert E.shape == (6, 3)
    x = np.sin(np.linspace(0, 20 * np.pi, 2000)) + 0.01 * rng.normal(size=2000)
    assert 1 <= pp.ami_lag(x) <= 50
    dim, frac = pp.false_nearest_neighbors(x, tau=25, max_dim=4)
    assert 1 <= dim <= 4 and len(frac) == 4
    # Kalman smoother recovers a random walk from noisy measurements
    w = np.cumsum(rng.normal(0, 0.1, 300))
    y = w + rng.normal(0, 1.0, 300)
    xs, Ps = pp.kalman_smoother(y, A=[[1]], C=[[1]], Q=[[0.01]], R=[[1.0]])
    assert np.mean((xs[:, 0] - w) ** 2) < np.mean((y - w) ** 2) / 3
    assert pp.detrend(np.arange(20.0)).std() < 1e-8
