> Collection of input–output series [u, y] of a first-order system whose time constant follows a class-specific sequence of three values (fast, medium, slow).

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.make_dynamic_sequences.html

# mvtsa.datasets.make_dynamic_sequences

mvtsa.datasets.make_dynamic_sequences(*n_classes=3*, *n_per_class=10*, *regime_length=80*, *noise=0.01*, *length_jitter=0.25*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/datasets/generators.html#make_dynamic_sequences)

Collection of input–output series `[u,y]` of a first-order system whose time constant follows a class-specific sequence of three values (fast, medium, slow). The static gain is one in every regime, so the classes differ only in their *dynamics* – the setting of the process-dynamics-aware correlation-based DTW of Bankó (2015, thesis II). Returns `(collection,labels)`.

## Examples using `mvtsa.datasets.make_dynamic_sequences`

!

[Process-dynamics-aware warping: DPCA-CBDTW](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/06_correlation_warping/plot_03_dynamic_cbdtw.html)

Process-dynamics-aware warping: DPCA-CBDTW
