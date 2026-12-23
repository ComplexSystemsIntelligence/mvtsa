> The segmentation container and the top-level shortcuts. Segmentation (change_points, n_samples[,...]) A segmentation of one series. One-line segmentation: segment(X, "pca", n_segments=4).

Source: https://complexsystemsintelligence.github.io/mvtsa/api/core.html

# Core objects

The segmentation container and the top-level shortcuts.

| [`Segmentation`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.Segmentation.html#mvtsa.Segmentation)(change_points, n_samples[, ...]) | A segmentation of one series. |
|---|---|
| [`segment`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segment.html#mvtsa.segment)(X[, method]) | One-line segmentation: `segment(X,"pca",n_segments=4)`. |
| [`pairwise_distances`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.pairwise_distances.html#mvtsa.pairwise_distances)(X[, Y, metric, n_jobs]) | Distance matrix of a collection (or between two collections). |
| [`as_series`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.as_series.html#mvtsa.as_series)(X, *[, dtype, name, allow_nan]) | Return `X` as a 2-D float array `(T,n)`. |
| [`as_collection`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.as_collection.html#mvtsa.as_collection)(data, *[, dtype, allow_nan]) | Return a collection of series as a list of `(T_i,n)` arrays. |
