> Segments with equal means and variances but different correlation structure: in every state the variables are driven by n_latent hidden factors through a different (random orthonormal) loading matrix, whose principal subspaces…

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.make_correlation_switching.html

# mvtsa.datasets.make_correlation_switching

mvtsa.datasets.make_correlation_switching(*n_segments=4*, *length=200*, *n_variables=3*, *n_latent=1*, *noise=0.05*, *n_states=None*, *min_angle_deg=45.0*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/datasets/generators.html#make_correlation_switching)

Segments with equal means and variances but different correlation structure: in every state the variables are driven by `n_latent` hidden factors through a different (random orthonormal) loading matrix, whose principal subspaces are at least `min_angle_deg` apart. Univariate statistics cannot see these changes; PCA-based methods can (the setting of correlation-based segmentation and warping).

## Examples using `mvtsa.datasets.make_correlation_switching`

!

[First steps: segment, look, evaluate](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/01_basics/plot_01_first_steps.html)

First steps: segment, look, evaluate

!

[PCA models: T², Q and similarity factors](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/01_basics/plot_03_pca_models.html)

PCA models: T², Q and similarity factors

!

[The merge hierarchy: segmentogram and persistence](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/02_cost_segmentation/plot_02_segmentogram.html)

The merge hierarchy: segmentogram and persistence

!

[PCA segmentation with the T² and Q statistics](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/03_latent_segmentation/plot_01_pca_t2_q.html)

PCA segmentation with the T² and Q statistics

!

[On-line segmentation with recursive PCA](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/03_latent_segmentation/plot_03_recursive_pca.html)

On-line segmentation with recursive PCA

!

[Fuzzy segmentation with the modified Gath–Geva algorithm](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/03_latent_segmentation/plot_04_fuzzy_segmentation.html)

Fuzzy segmentation with the modified Gath--Geva algorithm

!

[Tuning segmenter parameters](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/08_evaluation/plot_04_tuning.html)

Tuning segmenter parameters

!

[Monitoring a deployed model for drift](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/10_mlops/plot_02_drift_monitoring.html)

Monitoring a deployed model for drift

!

[Experiment tracking and model cards](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/10_mlops/plot_03_tracking_cards.html)

Experiment tracking and model cards
