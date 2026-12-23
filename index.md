> Multivariate time series analysis: segmentation (PCA, dynamic PCA, recursive PCA, fuzzy, Fisher-information, cost-based, Bayesian, HMM, self-supervised, consensus), elastic similarity and warping (DTW family, correlation-based DTW, MDPLA, soft-DTW, edit distances, episode alignment), clustering, representations, evaluation, visualization and MLOps tools.

Source: https://complexsystemsintelligence.github.io/mvtsa/

# mvtsa: segmentation, warping and clustering of multivariate time series

![mvtsa](https://complexsystemsintelligence.github.io/mvtsa/_images/banner.png)

**mvtsa** cuts multivariate time series into homogeneous segments, compares series whose time axes do not agree, and groups them. It implements the segmentation and warping methods developed at the University of Pannonia — PCA and dynamic-PCA segmentation, modified Gath–Geva fuzzy segmentation, recursive-PCA on-line segmentation, Fisher-information segmentation, correlation-based dynamic time warping, mixed piecewise-linear measures and episode alignment — next to the strongest methods of the field and several new ones, with tools to evaluate, validate, explain, simplify and operate the resulting models.

Segmentation

Costs (L2, Gaussian, linear, AR, kernel, PCA T²/Q, regression) × searches (bottom-up with merge hierarchy, top-down, optimal, PELT, window, SWAB); latent-variable, fuzzy and Fisher segmentation; BOCPD, HMM, ClaSP, FLUSS, state, predictive and consensus segmenters.

[Segmentation](https://complexsystemsintelligence.github.io/mvtsa/api/segmentation.html)

Warping

DTW with constraints, step patterns and lower bounds; derivative, weighted, amerced and shape DTW; LCSS, EDR, ERP, TWED, MSM; soft-DTW, GAK, SBD; correlation-based DTW, MPLA/SPLA/MDPLA and episode alignment.

[Warping and elastic similarity](https://complexsystemsintelligence.github.io/mvtsa/api/warping.html)

Clustering

k-means with DBA and soft-DTW centres, k-Shape, k-medoids, fuzzy c-medoids, hierarchical, spectral, density-based and consensus clustering; segment and trajectory clustering.

[Clustering](https://complexsystemsintelligence.github.io/mvtsa/api/clustering.html)

Representations

PCA, PPCA, recursive and dynamic PCA, similarity factors, SPD geometry; PAA, APCA, PLA, PIP, SAX, ABBA, SFA; episodes; features and path signatures; visibility and recurrence networks; matrix profiles.

[Representations](https://complexsystemsintelligence.github.io/mvtsa/api/representation.html)

Evaluation

F1, covering, Hausdorff; ARI/AMI; retrieval curves; stability and sensitivity; Friedman–Nemenyi and Wilcoxon–Holm tests; benchmarks and grid search.

[Evaluation and validation](https://complexsystemsintelligence.github.io/mvtsa/api/evaluation.html)

Model operations

Configurations as code, analysis pipelines, model files with checksums, a registry with stages, experiment tracking, data contracts, drift monitoring and model cards.

[Model operations](https://complexsystemsintelligence.github.io/mvtsa/api/mlops.html)

Gallery

Forty-eight runnable examples on synthetic data, simulated chemical processes and UEA & UCR collections; each ends with a parameter study.

[Example gallery](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/index.html)

Method lineage

Where every method comes from, with the original publications.

[Method lineage](https://complexsystemsintelligence.github.io/mvtsa/methods.html)

The book

*Segmentation, Warping and Clustering of Multivariate Time Series in Python*: methods, algorithms and every example of the gallery.

[The book](https://complexsystemsintelligence.github.io/mvtsa/book.html)

## Quick start

```python
import mvtsa as mv

X, cps, _ = mv.datasets.make_correlation_switching(n_segments=4, length=150)
seg = mv.segment(X, "pca", n_segments=4, n_components=1)     # PCA Q-statistic, bottom-up
mv.viz.plot_segmentation(X, seg, truth=cps)

C, y = mv.datasets.make_signatures(n_writers=6, n_per_writer=8)
D = mv.warping.CBDTW(n_segments=10, n_components=2).fit(C).pairwise()   # correlation-based DTW
labels = mv.clustering.KMedoids(6, metric="precomputed").fit(D).labels_

```
