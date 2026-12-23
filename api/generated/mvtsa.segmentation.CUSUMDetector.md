> Multivariate CUSUM change detector. The statistic accumulates the excess of the squared Mahalanobis distance of new samples from a reference distribution, S_t=max(0,S_t-1+m_t-n-k), and signals when it exceeds h;

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.CUSUMDetector.html

# mvtsa.segmentation.CUSUMDetector

classmvtsa.segmentation.CUSUMDetector(*k=0.5*, *h=20.0*, *warmup=50*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/online.html#CUSUMDetector)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Multivariate CUSUM change detector.

The statistic accumulates the excess of the squared Mahalanobis distance of new samples from a reference distribution, $S_t=\max(0,S_{t-1}+m_t-n-k)$, and signals when it exceeds `h`; after a signal the reference is re-estimated from the next `warmup` samples.

Parameters:

**k**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Allowance (slack) per sample, in units of the expected distance.

**h**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Decision limit.

**warmup**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Samples used to estimate the reference mean and covariance.

## Examples using `mvtsa.segmentation.CUSUMDetector`

!

[Segmentation of a data stream](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/04_modern_segmentation/plot_06_streaming.html)

Segmentation of a data stream
