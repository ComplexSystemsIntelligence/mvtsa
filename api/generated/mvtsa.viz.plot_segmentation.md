> Series with the segments shaded (state colours if the segmentation has state labels), change points as vertical lines, optional true change points (dashed, at the top) and segment fits ("mean" or "linear").

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.viz.plot_segmentation.html

# mvtsa.viz.plot_segmentation

mvtsa.viz.plot_segmentation(*X*, *segmentation*, *names=None*, *truth=None*, *fit=None*, *ax=None*, *stacked=None*, *standardize=True*, *title=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/viz/series.html#plot_segmentation)

Series with the segments shaded (state colours if the segmentation has state labels), change points as vertical lines, optional true change points (dashed, at the top) and segment fits (`"mean"` or `"linear"`).

Multivariate series are drawn standardized and vertically offset in one panel (`stacked=False`) or as small multiples (`stacked=True`; default for more than four variables). Returns the Axes (or Figure).

## Examples using `mvtsa.viz.plot_segmentation`

!

[First steps: segment, look, evaluate](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/01_basics/plot_01_first_steps.html)

First steps: segment, look, evaluate

!

[Costs and search strategies](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/02_cost_segmentation/plot_01_costs_and_search.html)

Costs and search strategies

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

[Operating ranges of an energy indicator](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/03_latent_segmentation/plot_06_energy_regression.html)

Operating ranges of an energy indicator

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

[Segmentation of a data stream](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/04_modern_segmentation/plot_06_streaming.html)

Segmentation of a data stream

!

[Clustering segments: recurring patterns across series](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/07_clustering/plot_04_segment_clustering.html)

Clustering segments: recurring patterns across series

!

[From analysis to a deployable model](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/10_mlops/plot_01_pipeline_registry.html)

From analysis to a deployable model

!

[Experiment tracking and model cards](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/10_mlops/plot_03_tracking_cards.html)

Experiment tracking and model cards

!

[Grade transitions of a polymerization reactor](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/11_applications/plot_01_polymer_grades.html)

Grade transitions of a polymerization reactor

!

[Operating regions of a pH neutralization process](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/11_applications/plot_02_ph_process.html)

Operating regions of a pH neutralization process

!

[Explaining operating regimes](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/11_applications/plot_03_regime_explanation.html)

Explaining operating regimes
