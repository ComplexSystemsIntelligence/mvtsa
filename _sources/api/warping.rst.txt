Warping and elastic similarity
==============================

.. currentmodule:: mvtsa.warping

.. automodule:: mvtsa.warping
   :no-members:

DTW and its variants, edit and kernel measures, soft-DTW, correlation-based and segment-level warping, episode alignment, averaging, diagnostics and learning.

Classes
-------

.. autosummary::
   :toctree: generated/
   :template: autosummary/class.rst

   DTWResult
   CBDTW
   PLADistance
   MixedSegmentDistance
   SegmentModel
   ElasticEnsemble

Functions
---------

.. autosummary::
   :toctree: generated/
   :template: autosummary/function.rst

   dtw
   dtw_path
   dtw_independent
   ddtw
   wdtw
   adtw
   shape_dtw
   fast_dtw
   lb_kim
   lb_keogh
   subsequence_dtw
   local_cost_matrix
   window_mask
   lcss
   edr
   erp
   twed
   msm
   soft_dtw
   soft_dtw_alignment
   soft_dtw_divergence
   gak
   ncc
   sbd
   segment_models
   segment_local_cost
   segment_dtw
   segpca_distance
   align
   align_episodes
   episode_distance
   episode_dtw
   dba
   soft_dtw_barycenter
   medoid
   path_statistics
   tightness_of_warping
   warping_function
   loo_1nn_accuracy
   learn_window
   learn_segment_weights

Constants
---------

.. autosummary::
   :toctree: generated/

   STEP_PATTERNS
   LOCAL_DISTANCES
