> Local model of every segment. kind="gaussian" returns (mean, covariance) pairs, "pca" (mean, loadings, eigenvalues), "mean" the mean vectors.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.segment_descriptors.html

# mvtsa.segmentation.segment_descriptors

mvtsa.segmentation.segment_descriptors(*X*, *segmentation*, *kind='gaussian'*, *n_components=2*, *scale=True*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/states.html#segment_descriptors)

Local model of every segment.

`kind="gaussian"` returns `(mean,covariance)` pairs, `"pca"``(mean,loadings,eigenvalues)`, `"mean"` the mean vectors.
