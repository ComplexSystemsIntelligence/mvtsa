"""Representations of multivariate time series: latent-variable models,
covariance geometry, piecewise, symbolic, qualitative (episode), feature,
signature, network, image and matrix-profile representations."""

from .episodes import (
    DIRECTION,
    PRIMITIVES,
    QTA_SUBSTITUTION,
    Episode,
    episode_string,
    multivariate_episodes,
    size_classes,
    triangular_episodes,
)
from .features import FEATURES, extract_features, feature_matrix, permutation_entropy, signature_features
from .graphs import (
    graph_features,
    horizontal_visibility_graph,
    ordinal_partition_network,
    recurrence_network,
    six_sigma_visibility_graph,
    spc_zones,
    visibility_graph,
    western_electric_rules,
)
from .images import (
    chebyshev_coefficients,
    dft_coefficients,
    gramian_angular_field,
    haar_dwt,
    markov_transition_field,
    recurrence_plot,
)
from .matrix_profile import auto_window, knn_profile, matrix_profile
from .pca_models import (
    PCAModel,
    PPCAModel,
    RecursivePCA,
    chordal_distance,
    eros_similarity,
    eros_weights,
    grassmann_distance,
    krzanowski_similarity,
    lambda_similarity,
    mean_distance_similarity,
    principal_angles,
    resolve_n_components,
    select_dpca_lag,
)
from .piecewise import PLA, apca, inverse_paa, paa, pip, pla
from .spd import (
    affine_invariant_distance,
    bures_wasserstein_distance,
    gaussian_jeffreys_divergence,
    gaussian_w2_distance,
    log_euclidean_distance,
    spd_mean,
)
from .symbolic import SAX, abba, sax, sfa

__all__ = [
    "PCAModel", "PPCAModel", "RecursivePCA", "select_dpca_lag", "resolve_n_components", "krzanowski_similarity",
    "lambda_similarity", "eros_similarity", "eros_weights", "principal_angles", "grassmann_distance",
    "chordal_distance", "mean_distance_similarity",
    "log_euclidean_distance", "affine_invariant_distance", "bures_wasserstein_distance", "gaussian_w2_distance",
    "gaussian_jeffreys_divergence", "spd_mean",
    "paa", "inverse_paa", "apca", "PLA", "pla", "pip",
    "SAX", "sax", "abba", "sfa",
    "Episode", "triangular_episodes", "episode_string", "size_classes", "multivariate_episodes", "PRIMITIVES",
    "DIRECTION", "QTA_SUBSTITUTION",
    "extract_features", "feature_matrix", "FEATURES", "permutation_entropy", "signature_features",
    "visibility_graph", "horizontal_visibility_graph", "six_sigma_visibility_graph", "spc_zones",
    "western_electric_rules", "ordinal_partition_network", "recurrence_network", "graph_features",
    "recurrence_plot", "gramian_angular_field", "markov_transition_field", "dft_coefficients", "haar_dwt",
    "chebyshev_coefficients",
    "knn_profile", "matrix_profile", "auto_window",
]
