Segmentation
============

.. currentmodule:: mvtsa.segmentation

.. automodule:: mvtsa.segmentation
   :no-members:

Segment costs and search strategies, latent-variable, fuzzy and Fisher-information segmentation, Bayesian, HMM, profile, state, predictive, consensus and on-line segmenters, model selection.

Classes
-------

.. autosummary::
   :toctree: generated/
   :template: autosummary/class.rst

   BaseSegmenter
   BaseCost
   CostL2
   CostL1
   CostNormal
   CostLinear
   CostAR
   CostPCA
   CostKernel
   CostRegression
   BottomUp
   TopDown
   SlidingWindow
   SWAB
   OptimalPartition
   PELT
   WindowDiscrepancy
   MergeTree
   PCASegmenter
   DPCASegmenter
   KrzanowskiSegmenter
   RecursivePCASegmenter
   GGSegmenter
   FisherSegmenter
   BOCPD
   GaussianHMMSegmenter
   ClaSPSegmenter
   FLUSSSegmenter
   StateSegmenter
   SparseGaussianStateSegmenter
   NeighborMergeSegmenter
   GraphBottomUp
   ClassifierHomogeneity
   RegressionHomogeneity
   PredictiveSegmenter
   ConsensusSegmenter
   StreamSegmenter
   CUSUMDetector

Functions
---------

.. autosummary::
   :toctree: generated/
   :template: autosummary/function.rst

   get_cost
   bic_penalty
   pca_segment_models
   monotone_labels
   fisher_information
   oed_criteria
   criterion_series
   finite_difference_sensitivities
   arx_sensitivities
   clasp_profile
   arc_curve
   segment_descriptors
   segment_distance_matrix
   boundary_agreement
   cost_curve
   relative_reduction
   knee_point
   permutation_test_segments
   select_n_segments
   penalty_path
   segment

Constants
---------

.. autosummary::
   :toctree: generated/

   COSTS
   SEGMENTERS
