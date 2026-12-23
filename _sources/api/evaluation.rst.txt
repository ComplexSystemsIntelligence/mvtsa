Evaluation and validation
=========================

.. currentmodule:: mvtsa.evaluation

.. automodule:: mvtsa.evaluation
   :no-members:

Segmentation and clustering metrics, retrieval curves, stability, sensitivity, statistical tests and benchmarks.

Classes
-------

.. autosummary::
   :toctree: generated/
   :template: autosummary/class.rst

   Benchmark

Functions
---------

.. autosummary::
   :toctree: generated/
   :template: autosummary/function.rst

   change_point_scores
   f1_score_cp
   covering
   hausdorff
   annotation_error
   mean_boundary_error
   state_scores
   evaluate_segmentation
   purity
   matched_accuracy
   clustering_scores
   silhouette
   dunn_index
   partition_coefficient
   partition_entropy
   knn_accuracy
   precision_recall_curve_knn
   mean_average_precision
   segmentation_stability
   clustering_stability
   sensitivity
   friedman_nemenyi
   wilcoxon_holm
   grid_search_segmenter
