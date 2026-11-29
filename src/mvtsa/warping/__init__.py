"""Elastic similarity measures and time warping.

Sample-level DTW and its variants (:mod:`.dtw`), edit distances, soft-DTW
and kernels (:mod:`.elastic`), segment-level correlation-based warping
(:mod:`.segment_dtw`), episode alignment (:mod:`.alignment`), averaging
(:mod:`.averaging`), path diagnostics (:mod:`.diagnostics`) and parameter
learning (:mod:`.learning`).
"""

from .alignment import align, align_episodes, episode_distance, episode_dtw
from .averaging import dba, medoid, soft_dtw_barycenter
from .diagnostics import path_statistics, tightness_of_warping, warping_function
from .dtw import (
    STEP_PATTERNS,
    DTWResult,
    adtw,
    ddtw,
    dtw,
    dtw_independent,
    dtw_path,
    fast_dtw,
    lb_keogh,
    lb_kim,
    local_cost_matrix,
    shape_dtw,
    subsequence_dtw,
    wdtw,
    window_mask,
)
from .elastic import edr, erp, gak, lcss, msm, ncc, sbd, soft_dtw, soft_dtw_alignment, soft_dtw_divergence, twed
from .learning import ElasticEnsemble, learn_segment_weights, learn_window, loo_1nn_accuracy
from .segment_dtw import (
    CBDTW,
    LOCAL_DISTANCES,
    MixedSegmentDistance,
    PLADistance,
    SegmentModel,
    segment_dtw,
    segment_local_cost,
    segment_models,
    segpca_distance,
)

__all__ = [
    "dtw", "dtw_path", "DTWResult", "dtw_independent", "ddtw", "wdtw", "adtw", "shape_dtw", "fast_dtw", "lb_kim",
    "lb_keogh", "subsequence_dtw", "local_cost_matrix", "window_mask", "STEP_PATTERNS",
    "lcss", "edr", "erp", "twed", "msm", "soft_dtw", "soft_dtw_alignment", "soft_dtw_divergence", "gak", "ncc", "sbd",
    "CBDTW", "PLADistance", "MixedSegmentDistance", "SegmentModel", "segment_models", "segment_local_cost",
    "segment_dtw", "segpca_distance", "LOCAL_DISTANCES",
    "align", "align_episodes", "episode_distance", "episode_dtw",
    "dba", "soft_dtw_barycenter", "medoid",
    "path_statistics", "tightness_of_warping", "warping_function",
    "loo_1nn_accuracy", "learn_window", "learn_segment_weights", "ElasticEnsemble",
]
