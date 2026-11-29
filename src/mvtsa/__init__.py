"""mvtsa -- multivariate time series analysis: segmentation, warping and clustering.

The package collects the time series segmentation, elastic similarity and
clustering methods developed by János Abonyi and his co-workers at the
University of Pannonia since 2003 -- PCA- and dynamic-PCA-based
segmentation, fuzzy segmentation with time-constrained PPCA clusters,
recursive-PCA on-line segmentation, Fisher-information-based goal-oriented
segmentation, correlation-based dynamic time warping, mixed dissimilarities
of piecewise linear approximations, episode-based trend analysis -- together
with the state of the art of the field and new methods, with evaluation,
visualization and MLOps tools.

Quick start::

    import mvtsa as mv
    X, cps, _ = mv.datasets.make_correlation_switching(n_segments=4, random_state=0)
    seg = mv.segment(X, "pca", n_segments=4, n_components=1)
    mv.viz.plot_segmentation(X, seg, truth=cps)

Subpackages: :mod:`mvtsa.segmentation`, :mod:`mvtsa.warping`,
:mod:`mvtsa.clustering`, :mod:`mvtsa.representation`,
:mod:`mvtsa.evaluation`, :mod:`mvtsa.viz`, :mod:`mvtsa.mlops`,
:mod:`mvtsa.datasets`; modules :mod:`mvtsa.preprocessing`,
:mod:`mvtsa.distances`, :mod:`mvtsa.simplify`, :mod:`mvtsa.explain`,
:mod:`mvtsa.io`.
"""

__version__ = "1.0.1"

from . import (  # noqa: E402
    clustering,
    datasets,
    distances,
    evaluation,
    explain,
    io,
    mlops,
    preprocessing,
    representation,
    segmentation,
    simplify,
    viz,
    warping,
)
from ._base import Segmentation, as_collection, as_series  # noqa: E402
from .distances import pairwise_distances  # noqa: E402
from .segmentation import segment  # noqa: E402

__all__ = ["Segmentation", "as_series", "as_collection", "segment", "pairwise_distances", "segmentation", "warping",
           "clustering", "representation", "evaluation", "viz", "mlops", "datasets", "preprocessing", "distances",
           "simplify", "explain", "io", "__version__"]
