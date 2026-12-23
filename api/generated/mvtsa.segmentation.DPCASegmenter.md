> Process-dynamics-aware segmentation with dynamic PCA. Every sample is extended with its lags past values (Ku, Storer and Georgakis, 1995) and the PCA costs are evaluated on the extended matrix, so that segments become homogeneous…

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.DPCASegmenter.html

# mvtsa.segmentation.DPCASegmenter

classmvtsa.segmentation.DPCASegmenter(*n_segments=2*, *lags='auto'*, *n_components=0.95*, *statistic='Q'*, *search='bottomup'*, *initial_size=10*, *aggregate='sum'*, *scale=True*, *max_lag=5*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/latent.html#DPCASegmenter)

Bases: [`PCASegmenter`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.PCASegmenter.html#mvtsa.segmentation.PCASegmenter)

Process-dynamics-aware segmentation with dynamic PCA.

Every sample is extended with its `lags` past values (Ku, Storer and Georgakis, 1995) and the PCA costs are evaluated on the extended matrix, so that segments become homogeneous in their *dynamics*, not only in their static correlation (Bankó, Dobos and Abonyi, 2011).

Parameters:

**lags**[`int`](https://docs.python.org/3/builtins/functions.html#int) or “auto”

Number of lags; `"auto"` uses `select_dpca_lag()` (Ku et al.).

**max_lag**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Upper bound of the automatic lag selection.

**Other parameters as in :class:`PCASegmenter`.**

## Examples using `mvtsa.segmentation.DPCASegmenter`

!

[Dynamic PCA segmentation](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/03_latent_segmentation/plot_02_dynamic_pca.html)

Dynamic PCA segmentation

!

[Operating regions of a pH neutralization process](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/11_applications/plot_02_ph_process.html)

Operating regions of a pH neutralization process
