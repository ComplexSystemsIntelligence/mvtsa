# Changelog

## 1.0.1 (2026-11-29)

* The PCA cost with the Q statistic keeps at most `n - 1` components: a
  variance fraction (the default 0.95) that resolved to every component made
  the cost vanish, so `BottomUp("pca")` and `PCASegmenter()` with default
  settings returned arbitrary change points on series with switching
  correlation structures.
* Book: the display face is found with both generations of the raleway
  package (TeX Live 2023 and 2025); a duplicate figure label is removed.

## 1.0 (2026-11-29)

First public release.

* Segmentation: 8 costs × 7 search strategies with a merge hierarchy
  (segmentogram, persistence, relative reduction rate); PCA, dynamic-PCA,
  Krzanowski, recursive-PCA (with retrospective localization), modified
  Gath–Geva fuzzy and Fisher-information segmentation; BOCPD, sticky Gaussian
  HMM, sparse Gaussian states, ClaSP and FLUSS (half-window centred), state,
  predictive, consensus, streaming and CUSUM segmenters; five rules for the
  number of segments.
* Warping: DTW family with compiled kernels, edit and kernel measures,
  soft-DTW with expected alignments, correlation-based DTW with static and
  dynamic PCA and Riemannian or mixed segment distances, MPLA/SPLA/MDPLA,
  episode alignment, barycenters, diagnostics and learning.
* Clustering, representations, evaluation, simplification, explanation,
  visualization and model operations (pipelines, registry, tracking, contracts,
  drift monitoring, model cards, command line).
* Data: generators, pH and MMA reactor simulators, three bundled UEA & UCR
  collections and fetchers.
* 48 gallery examples; companion book.
