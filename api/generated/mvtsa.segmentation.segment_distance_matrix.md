> Pairwise distances of segment descriptors. Metrics: "gaussian_w2" (2-Wasserstein of the Gaussians), "jeffreys" (symmetric KL), "log_euclidean" (covariances only), "krzanowski" (1-s_PCA plus mean_weight times the squared mean…

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.segment_distance_matrix.html

# mvtsa.segmentation.segment_distance_matrix

mvtsa.segmentation.segment_distance_matrix(*descriptors*, *metric='gaussian_w2'*, *mean_weight=1.0*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/states.html#segment_distance_matrix)

Pairwise distances of segment descriptors.

Metrics: `"gaussian_w2"` (2-Wasserstein of the Gaussians), `"jeffreys"` (symmetric KL), `"log_euclidean"` (covariances only), `"krzanowski"` ($1-s_{PCA}$ plus `mean_weight` times the squared mean distance; PCA descriptors), `"euclidean"` (means).
