"""Segmentation of multivariate time series.

Cost functions and search strategies (:mod:`.costs`, :mod:`.search`),
latent-variable segmentation (:mod:`.latent`, :mod:`.fuzzy`,
:mod:`.fisher`), probabilistic and self-supervised methods
(:mod:`.bayesian`, :mod:`.hmm`, :mod:`.profiles`, :mod:`.states`,
:mod:`.predictive`), ensembles, model selection and streaming.
"""

from .._base import BaseSegmenter, Segmentation
from .bayesian import BOCPD
from .consensus import ConsensusSegmenter, boundary_agreement
from .costs import (
    COSTS,
    BaseCost,
    CostAR,
    CostKernel,
    CostL1,
    CostL2,
    CostLinear,
    CostNormal,
    CostPCA,
    CostRegression,
    get_cost,
)
from .fisher import (
    FisherSegmenter,
    arx_sensitivities,
    criterion_series,
    finite_difference_sensitivities,
    fisher_information,
    oed_criteria,
)
from .fuzzy import GGSegmenter, monotone_labels
from .hmm import GaussianHMMSegmenter
from .latent import DPCASegmenter, KrzanowskiSegmenter, PCASegmenter, RecursivePCASegmenter, pca_segment_models
from .neighbors import GraphBottomUp, NeighborMergeSegmenter
from .online import CUSUMDetector, StreamSegmenter
from .predictive import ClassifierHomogeneity, PredictiveSegmenter, RegressionHomogeneity
from .profiles import ClaSPSegmenter, FLUSSSegmenter, arc_curve, clasp_profile
from .search import (
    PELT,
    SWAB,
    BottomUp,
    MergeTree,
    OptimalPartition,
    SlidingWindow,
    TopDown,
    WindowDiscrepancy,
    bic_penalty,
)
from .selection import (
    cost_curve,
    knee_point,
    penalty_path,
    permutation_test_segments,
    relative_reduction,
    select_n_segments,
)
from .states import SparseGaussianStateSegmenter, StateSegmenter, segment_descriptors, segment_distance_matrix

__all__ = [
    "Segmentation", "BaseSegmenter",
    "BaseCost", "CostL2", "CostL1", "CostNormal", "CostLinear", "CostAR", "CostPCA", "CostKernel", "CostRegression",
    "COSTS", "get_cost",
    "BottomUp", "TopDown", "SlidingWindow", "SWAB", "OptimalPartition", "PELT", "WindowDiscrepancy", "MergeTree",
    "bic_penalty",
    "PCASegmenter", "DPCASegmenter", "KrzanowskiSegmenter", "RecursivePCASegmenter", "pca_segment_models",
    "GGSegmenter", "monotone_labels",
    "FisherSegmenter", "fisher_information", "oed_criteria", "criterion_series", "finite_difference_sensitivities",
    "arx_sensitivities",
    "BOCPD", "GaussianHMMSegmenter", "ClaSPSegmenter", "FLUSSSegmenter", "clasp_profile", "arc_curve",
    "StateSegmenter", "SparseGaussianStateSegmenter", "segment_descriptors", "segment_distance_matrix",
    "NeighborMergeSegmenter", "GraphBottomUp", "ClassifierHomogeneity", "RegressionHomogeneity", "PredictiveSegmenter",
    "ConsensusSegmenter", "boundary_agreement",
    "cost_curve", "relative_reduction", "knee_point", "permutation_test_segments", "select_n_segments", "penalty_path",
    "StreamSegmenter", "CUSUMDetector",
    "segment", "SEGMENTERS",
]

SEGMENTERS = {
    "bottomup": BottomUp,
    "topdown": TopDown,
    "pelt": PELT,
    "optimal": OptimalPartition,
    "window": WindowDiscrepancy,
    "sliding": SlidingWindow,
    "swab": SWAB,
    "pca": PCASegmenter,
    "dpca": DPCASegmenter,
    "krzanowski": KrzanowskiSegmenter,
    "rpca": RecursivePCASegmenter,
    "fuzzy": GGSegmenter,
    "bocpd": BOCPD,
    "hmm": GaussianHMMSegmenter,
    "clasp": ClaSPSegmenter,
    "fluss": FLUSSSegmenter,
    "states": StateSegmenter,
    "sparse_gaussian": SparseGaussianStateSegmenter,
    "predictive": PredictiveSegmenter,
}


def segment(X, method: str = "bottomup", **params):
    """One-line segmentation: ``segment(X, "pca", n_segments=4)``.

    ``method`` is a key of ``SEGMENTERS``; the keyword arguments are the
    parameters of that segmenter. Returns a :class:`~mvtsa.Segmentation`.
    """
    key = method.lower()
    if key not in SEGMENTERS:
        raise ValueError(f"unknown method {method!r}; choose from {sorted(SEGMENTERS)}")
    return SEGMENTERS[key](**params).segment(X)
