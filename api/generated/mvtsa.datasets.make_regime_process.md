> Recurring operating regimes of a process: every regime has its own operating point and latent correlation structure; the regimes recur in random order with smooth transitions. Returns (X, change_points, states);

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.make_regime_process.html

# mvtsa.datasets.make_regime_process

mvtsa.datasets.make_regime_process(*n_regimes=3*, *n_segments=8*, *length=150*, *n_variables=4*, *noise=0.1*, *vary=0.4*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/datasets/generators.html#make_regime_process)

Recurring operating regimes of a process: every regime has its own operating point and latent correlation structure; the regimes recur in random order with smooth transitions. Returns `(X,change_points,states)`; `states` labels the recurring regimes (state detection).

## Examples using `mvtsa.datasets.make_regime_process`

!

[Recurring operating states](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/04_modern_segmentation/plot_02_states.html)

Recurring operating states

!

[Clustering segments: recurring patterns across series](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/07_clustering/plot_04_segment_clustering.html)

Clustering segments: recurring patterns across series

!

[A one-page segmentation report](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/09_visualization/plot_01_dashboard.html)

A one-page segmentation report

!

[From analysis to a deployable model](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/10_mlops/plot_01_pipeline_registry.html)

From analysis to a deployable model

!

[Explaining operating regimes](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/11_applications/plot_03_regime_explanation.html)

Explaining operating regimes
