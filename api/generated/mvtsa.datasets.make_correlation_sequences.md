> Collection whose classes differ only in the sequence of correlation structures. A pool of n_regimes latent-factor loading patterns is shared by all classes;

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.make_correlation_sequences.html

# mvtsa.datasets.make_correlation_sequences

mvtsa.datasets.make_correlation_sequences(*n_classes=4*, *n_per_class=10*, *n_regimes=4*, *regime_length=40*, *n_variables=8*, *n_latent=2*, *noise=0.5*, *length_jitter=0.3*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/datasets/generators.html#make_correlation_sequences)

Collection whose classes differ only in the *sequence of correlation structures*.

A pool of `n_regimes` latent-factor loading patterns is shared by all classes; a class is a random sequence of four regimes from the pool, and every series of the class realizes it with random regime durations and white latent factors. All channels have zero mean and unit variance in every regime, so the series look like noise to lock-step and sample-level elastic measures, while correlation-based DTW (Bankó and Abonyi, 2012) sees the regime sequence. Returns `(collection,labels)`.

## Examples using `mvtsa.datasets.make_correlation_sequences`

!

[When the information is in the correlation structure](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/06_correlation_warping/plot_02_correlation_sequences.html)

When the information is in the correlation structure
