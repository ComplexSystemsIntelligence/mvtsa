> All segmentation scores at once. margin may be a fraction of the series length. If true_states (per segment of true) are given and pred carries state labels, the state detection scores are added;

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.evaluation.evaluate_segmentation.html

# mvtsa.evaluation.evaluate_segmentation

mvtsa.evaluation.evaluate_segmentation(*true*, *pred*, *n_samples=None*, *margin=0.01*, *true_states=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/evaluation/segmentation_metrics.html#evaluate_segmentation)

All segmentation scores at once.

`margin` may be a fraction of the series length. If `true_states` (per segment of `true`) are given and `pred` carries state labels, the state detection scores are added; the segment-label ARI is always added.

## Examples using `mvtsa.evaluation.evaluate_segmentation`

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

[Fuzzy segmentation with the modified Gath–Geva algorithm](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/03_latent_segmentation/plot_04_fuzzy_segmentation.html)

Fuzzy segmentation with the modified Gath--Geva algorithm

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

[Predictive homogeneity with any scikit-learn model](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/04_modern_segmentation/plot_04_predictive.html)

Predictive homogeneity with any scikit-learn model

!

[Consensus of segmentations](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/04_modern_segmentation/plot_05_consensus.html)

Consensus of segmentations

!

[Measuring segmentation quality](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/08_evaluation/plot_01_metrics.html)

Measuring segmentation quality

!

[Tuning segmenter parameters](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/08_evaluation/plot_04_tuning.html)

Tuning segmenter parameters

!

[Experiment tracking and model cards](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/10_mlops/plot_03_tracking_cards.html)

Experiment tracking and model cards
