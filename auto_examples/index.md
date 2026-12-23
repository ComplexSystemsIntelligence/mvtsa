> Every example generates or loads its own data – synthetic series whose segments, regimes, classes or warpings are known, simulated chemical processes (a pH neutralization reactor and the methyl methacrylate polymerization…

Source: https://complexsystemsintelligence.github.io/mvtsa/auto_examples/index.html

# Example gallery

Every example generates or loads its own data – synthetic series whose segments, regimes, classes or warpings are known, simulated chemical processes (a pH neutralization reactor and the methyl methacrylate polymerization reactor), and three real collections of the UEA & UCR archives – explains the method, draws the result and ends with a short study of the main parameter. The same scripts produce the figures of the book; the code printed in the book is extracted from them.

## First steps: series, segmentations, representations, PCA models

!

[First steps: segment, look, evaluate](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/01_basics/plot_01_first_steps.html)

First steps: segment, look, evaluate

!

[Representations: PAA, PLA, SAX, episodes](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/01_basics/plot_02_representations.html)

Representations: PAA, PLA, SAX, episodes

!

[PCA models: T², Q and similarity factors](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/01_basics/plot_03_pca_models.html)

PCA models: T², Q and similarity factors

## Cost-based segmentation: costs, search strategies, number of segments

!

[Costs and search strategies](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/02_cost_segmentation/plot_01_costs_and_search.html)

Costs and search strategies

!

[The merge hierarchy: segmentogram and persistence](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/02_cost_segmentation/plot_02_segmentogram.html)

The merge hierarchy: segmentogram and persistence

!

[How many segments?](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/02_cost_segmentation/plot_03_number_of_segments.html)

How many segments?

## Latent-variable segmentation: PCA, dynamic PCA, recursive PCA, fuzzy and Fisher segmentation

!

[PCA segmentation with the T² and Q statistics](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/03_latent_segmentation/plot_01_pca_t2_q.html)

PCA segmentation with the T² and Q statistics

!

[Dynamic PCA segmentation](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/03_latent_segmentation/plot_02_dynamic_pca.html)

Dynamic PCA segmentation

!

[On-line segmentation with recursive PCA](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/03_latent_segmentation/plot_03_recursive_pca.html)

On-line segmentation with recursive PCA

!

[Fuzzy segmentation with the modified Gath–Geva algorithm](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/03_latent_segmentation/plot_04_fuzzy_segmentation.html)

Fuzzy segmentation with the modified Gath--Geva algorithm

!

[Informative segments for parameter estimation (MMA polymerization)](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/03_latent_segmentation/plot_05_fisher_mma.html)

Informative segments for parameter estimation (MMA polymerization)

!

[Operating ranges of an energy indicator](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/03_latent_segmentation/plot_06_energy_regression.html)

Operating ranges of an energy indicator

## Probabilistic, profile-based and state-based segmentation

!

[Bayesian on-line change point detection](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/04_modern_segmentation/plot_01_bocpd.html)

Bayesian on-line change point detection

!

[Recurring operating states](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/04_modern_segmentation/plot_02_states.html)

Recurring operating states

!

[Shape changes: ClaSP and FLUSS](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/04_modern_segmentation/plot_03_clasp_fluss.html)

Shape changes: ClaSP and FLUSS

!

[Predictive homogeneity with any scikit-learn model](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/04_modern_segmentation/plot_04_predictive.html)

Predictive homogeneity with any scikit-learn model

!

[Consensus of segmentations](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/04_modern_segmentation/plot_05_consensus.html)

Consensus of segmentations

!

[Segmentation of a data stream](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/04_modern_segmentation/plot_06_streaming.html)

Segmentation of a data stream

## Elastic similarity: DTW and its relatives

!

[Dynamic time warping and global constraints](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/05_warping/plot_01_dtw_basics.html)

Dynamic time warping and global constraints

!

[A family of elastic measures on Cylinder–Bell–Funnel](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/05_warping/plot_02_dtw_variants.html)

A family of elastic measures on Cylinder--Bell--Funnel

!

[Soft-DTW: a differentiable alignment and its uncertainty](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/05_warping/plot_03_soft_dtw.html)

Soft-DTW: a differentiable alignment and its uncertainty

!

[Diagnosing and tuning warping](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/05_warping/plot_04_diagnostics_learning.html)

Diagnosing and tuning warping

## Correlation-based and segment-level warping

!

[Correlation-based dynamic time warping](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/06_correlation_warping/plot_01_cbdtw_signatures.html)

Correlation-based dynamic time warping

!

[When the information is in the correlation structure](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/06_correlation_warping/plot_02_correlation_sequences.html)

When the information is in the correlation structure

!

[Process-dynamics-aware warping: DPCA-CBDTW](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/06_correlation_warping/plot_03_dynamic_cbdtw.html)

Process-dynamics-aware warping: DPCA-CBDTW

!

[Real data: Japanese vowels and Riemannian local distances](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/06_correlation_warping/plot_04_japanese_vowels.html)

Real data: Japanese vowels and Riemannian local distances

!

[Piecewise linear warping: MPLA, SPLA and MDPLA](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/06_correlation_warping/plot_05_pla_mdpla.html)

Piecewise linear warping: MPLA, SPLA and MDPLA

!

[A multivariate mixed segment distance](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/06_correlation_warping/plot_06_mixed_segments.html)

A multivariate mixed segment distance

!

[Comparing qualitative trends: episode alignment](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/06_correlation_warping/plot_07_episodes.html)

Comparing qualitative trends: episode alignment

## Clustering time series, segments and trajectories

!

[Partitional clustering: k-means, k-Shape, k-medoids](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/07_clustering/plot_01_partitional.html)

Partitional clustering: k-means, k-Shape, k-medoids

!

[Hierarchical clustering and distance maps](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/07_clustering/plot_02_hierarchical_maps.html)

Hierarchical clustering and distance maps

!

[Clustering multivariate recordings: BasicMotions](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/07_clustering/plot_03_basic_motions.html)

Clustering multivariate recordings: BasicMotions

!

[Clustering segments: recurring patterns across series](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/07_clustering/plot_04_segment_clustering.html)

Clustering segments: recurring patterns across series

!

[Objects that move together: trajectory clustering](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/07_clustering/plot_05_trajectories.html)

Objects that move together: trajectory clustering

## Evaluation, validation and benchmarking

!

[Measuring segmentation quality](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/08_evaluation/plot_01_metrics.html)

Measuring segmentation quality

!

[Is the segmentation stable?](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/08_evaluation/plot_02_stability.html)

Is the segmentation stable?

!

[Benchmarking segmenters with statistical tests](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/08_evaluation/plot_03_benchmark.html)

Benchmarking segmenters with statistical tests

!

[Tuning segmenter parameters](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/08_evaluation/plot_04_tuning.html)

Tuning segmenter parameters

## Visualization and interpretation

!

[A one-page segmentation report](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/09_visualization/plot_01_dashboard.html)

A one-page segmentation report

!

[Six-sigma visibility graphs](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/09_visualization/plot_02_visibility_graphs.html)

Six-sigma visibility graphs

!

[Series as images and networks](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/09_visualization/plot_03_recurrence_images.html)

Series as images and networks

!

[Looking inside alignments and collections](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/09_visualization/plot_04_warping_maps.html)

Looking inside alignments and collections

## Reproducible analyses and model operations

!

[From analysis to a deployable model](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/10_mlops/plot_01_pipeline_registry.html)

From analysis to a deployable model

!

[Monitoring a deployed model for drift](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/10_mlops/plot_02_drift_monitoring.html)

Monitoring a deployed model for drift

!

[Experiment tracking and model cards](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/10_mlops/plot_03_tracking_cards.html)

Experiment tracking and model cards

## Case studies

!

[Grade transitions of a polymerization reactor](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/11_applications/plot_01_polymer_grades.html)

Grade transitions of a polymerization reactor

!

[Operating regions of a pH neutralization process](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/11_applications/plot_02_ph_process.html)

Operating regions of a pH neutralization process

!

[Explaining operating regimes](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/11_applications/plot_03_regime_explanation.html)

Explaining operating regimes

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
