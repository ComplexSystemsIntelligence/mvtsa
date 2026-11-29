"""Static visualizations (matplotlib). Every function returns its Axes or
Figure and accepts ``ax=`` where a single panel is drawn."""

from ._style import BRAND, CATEGORICAL, OKABE_ITO
from .clustering import fuzzy_sammon, plot_cluster_prototypes, plot_dendrogram, plot_distance_matrix, plot_embedding, sammon
from .evaluation import (
    plot_critical_difference,
    plot_metric_heatmap,
    plot_precision_recall,
    plot_stability,
    segmentation_dashboard,
)
from .representation import plot_episodes, plot_pla, plot_recurrence, plot_sax, plot_visibility_graph
from .segmentation import (
    plot_boundary_agreement,
    plot_contributions,
    plot_cost_curve,
    plot_pca_statistics,
    plot_segment_loadings,
    plot_segmentogram,
    plot_transition_graph,
)
from .series import (
    plot_fuzzy_segmentation,
    plot_profile,
    plot_run_length,
    plot_segmentation,
    plot_series,
    plot_states,
)
from .warping import (
    plot_alignment,
    plot_alignment_uncertainty,
    plot_average,
    plot_cost_matrix,
    plot_segment_alignment,
    plot_warping_function,
)

__all__ = [
    "plot_series", "plot_segmentation", "plot_fuzzy_segmentation", "plot_states", "plot_profile", "plot_run_length",
    "plot_cost_curve", "plot_segmentogram", "plot_boundary_agreement", "plot_pca_statistics", "plot_segment_loadings",
    "plot_contributions", "plot_transition_graph",
    "plot_alignment", "plot_cost_matrix", "plot_alignment_uncertainty", "plot_warping_function",
    "plot_segment_alignment", "plot_average",
    "sammon", "fuzzy_sammon", "plot_dendrogram", "plot_cluster_prototypes", "plot_distance_matrix", "plot_embedding",
    "plot_pla", "plot_sax", "plot_episodes", "plot_recurrence", "plot_visibility_graph",
    "plot_critical_difference", "plot_precision_recall", "plot_metric_heatmap", "plot_stability",
    "segmentation_dashboard", "BRAND", "OKABE_ITO", "CATEGORICAL",
]
