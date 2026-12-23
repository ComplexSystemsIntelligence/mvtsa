Representations
===============

.. currentmodule:: mvtsa.representation

.. automodule:: mvtsa.representation
   :no-members:

PCA and probabilistic PCA models, recursive PCA, similarity factors, SPD geometry, piecewise and symbolic approximations, qualitative episodes, features and path signatures, graphs, images and matrix profiles.

Classes
-------

.. autosummary::
   :toctree: generated/
   :template: autosummary/class.rst

   PCAModel
   PPCAModel
   RecursivePCA
   PLA
   SAX
   Episode

Functions
---------

.. autosummary::
   :toctree: generated/
   :template: autosummary/function.rst

   select_dpca_lag
   resolve_n_components
   krzanowski_similarity
   lambda_similarity
   eros_similarity
   eros_weights
   principal_angles
   grassmann_distance
   chordal_distance
   mean_distance_similarity
   log_euclidean_distance
   affine_invariant_distance
   bures_wasserstein_distance
   gaussian_w2_distance
   gaussian_jeffreys_divergence
   spd_mean
   paa
   inverse_paa
   apca
   pla
   pip
   sax
   abba
   sfa
   triangular_episodes
   episode_string
   size_classes
   multivariate_episodes
   extract_features
   feature_matrix
   permutation_entropy
   signature_features
   visibility_graph
   horizontal_visibility_graph
   six_sigma_visibility_graph
   spc_zones
   western_electric_rules
   ordinal_partition_network
   recurrence_network
   graph_features
   recurrence_plot
   gramian_angular_field
   markov_transition_field
   dft_coefficients
   haar_dwt
   chebyshev_coefficients
   knn_profile
   matrix_profile
   auto_window

Constants
---------

.. autosummary::
   :toctree: generated/

   PRIMITIVES
   DIRECTION
   QTA_SUBSTITUTION
   FEATURES
