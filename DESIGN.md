# mvtsa — design contract

This document is the single source of truth for notation, API conventions and
code organisation. Every module, docstring, example and book chapter follows it.
The visual identity and the book conventions are shared with the sister projects
`fuzzyclust`, `graphclust`, `nocad`, `hatvis` and `spmviz` (ComplexSystemsIntelligence).

## 1. Unified notation (docstrings, Sphinx and the book)

| Symbol | Meaning | Code name |
|---|---|---|
| $\mathbf{X}\in\mathbb{R}^{T\times n}$ | multivariate time series, rows are samples | `X` (array `(T, n)`; a 1-D array is univariate) |
| $\mathbf{x}_t$ | sample at time $t$ | `X[t]` |
| $T$, $n$ | length, number of variables | `n_samples`, `n_variables` |
| $\mathcal{C}=\{\mathbf{X}^{(1)},\dots,\mathbf{X}^{(N)}\}$ | collection (possibly different lengths) | list of arrays |
| $0=\tau_0<\tau_1<\dots<\tau_{c-1}<\tau_c=T$ | change points; segment $k$ is $[\tau_{k-1},\tau_k)$ | `seg.change_points` (interior only), `seg.bounds` |
| $c$ | number of segments | `n_segments` |
| $\mathcal{S}$ | segmentation | `Segmentation` |
| $\ell(a,b)$ | cost of the segment $[a,b)$ | `cost.error(a, b)` |
| $\beta$ | penalty per change point | `penalty` |
| $p$ | number of principal components (int, or float in (0, 1) = explained variance) | `n_components` |
| $\mathbf{U}_p$, $\boldsymbol\Lambda_p$ | loadings and eigenvalues of a PCA model | `components_`, `explained_variance_` |
| $T^2_t=\mathbf{y}_t\T\boldsymbol\Lambda_p^{-1}\mathbf{y}_t$ | Hotelling statistic of sample $t$ | `t2_statistic` |
| $Q_t=\lVert\mathbf{x}_t-\mathbf{U}_p\mathbf{U}_p\T\mathbf{x}_t\rVert^2$ | reconstruction error (SPE) | `q_statistic` |
| $s_{\mathrm{PCA}}=\frac1p\operatorname{tr}(\mathbf{U}\T\mathbf{V}\mathbf{V}\T\mathbf{U})$ | Krzanowski similarity | `krzanowski_similarity` |
| $L$ | number of lags of dynamic PCA | `lags` |
| $\lambda$ | forgetting factor | `forgetting` |
| $\mathbf{F}=\sum_t\mathbf{S}_t\T\mathbf{Q}\mathbf{S}_t$ | Fisher information from sensitivities $\mathbf{S}_t=\partial\mathbf{y}_t/\partial\boldsymbol\theta$ | `fisher_information` |
| $\mathbf{C}\in\mathbb{R}^{T_x\times T_y}$ | local cost matrix of two series | `local_cost_matrix` |
| $\pi=((i_1,j_1),\dots,(i_K,j_K))$ | warping path | `res.path` (array `(K, 2)`) |
| $D(i,j)$ | accumulated cost | `res.accumulated` |
| $w$ | warping window (int samples, float fraction, `("itakura", s)`) | `window` |
| $\gamma$ | soft-minimum temperature | `gamma` |
| $\mathbf{D}\in\mathbb{R}^{N\times N}$ | distance matrix of a collection | `pairwise_distances` |
| $\mathbf{U}\in[0,1]^{N\times K}$ | fuzzy memberships | `memberships_` |

Conventions:

* Change points are **interior** sample indices (the first sample of the new
  segment); `0` and `T` are never listed.
* Every segmenter has `fit(X)` → `self.segmentation_` and `segment(X)` →
  `Segmentation`; clusterers have `fit` → `labels_` and `fit_predict`.
* Parameters are constructor arguments only (scikit-learn style); `get_params`,
  `set_params`, `to_config` and `from_config` round-trip every object.
* Standardization is explicit: segmenters standardize with the statistics of
  the series they segment unless `scale=False`; warping models standardize with
  the statistics of the fitted collection.
* Random behaviour is controlled by `random_state`.

## 2. Code organisation

```
src/mvtsa/
  _base.py            Segmentation, BaseSegmenter, input validation
  _numba.py           optional compilation (MVTSA_DISABLE_NUMBA=1 disables it)
  preprocessing.py    scaling, resampling, smoothing, lags, embeddings, Kalman smoother
  representation/     pca_models, spd, piecewise, symbolic, episodes, features, graphs, images, matrix_profile
  segmentation/       costs, search, neighbors, latent, fisher, fuzzy, bayesian, hmm, profiles, states,
                      predictive, consensus, selection, online
  warping/            _dp kernels, dtw, elastic, segment_dtw, alignment, averaging, diagnostics, learning
  distances.py        registry and pairwise distance matrices
  clustering/         partitional, distance_based, feature_based
  evaluation/         segmentation_metrics, clustering_metrics, validation
  simplify.py, explain.py
  mlops/              config, pipeline, registry, monitoring
  io.py, cli.py
  viz/                _style, series, segmentation, warping, clustering, representation, evaluation
  datasets/           generators, bundled data, fetchers
```

## 3. Examples and book

* Every example is a sphinx-gallery script `examples/<section>/plot_xx_name.py`
  with a docstring title, `# %%` cells, `# [snippet:name]` / `# [/snippet:name]`
  markers for the code printed in the book, and `plt.show()` at the end.
* Every example ends with a short parameter study.
* `book/build_figures.py` runs all scripts and writes their figures to
  `book/figures/<section>/<script>_<n>.pdf`; chapters include them with
  `\exfig` and the code with `\pysnippet`.
* Book chapters start with a roadmap box, explain concepts with TikZ figures,
  state algorithms in `algobox` and end their theory sections with a
  `summarybox`.

## 4. Visual identity

Pannon blue `#285780` for structure, the Okabe–Ito palette for data
(`viz._style`), Raleway for display type, IBM Plex Mono for code (see
`book/cover/brand.tex` and `docs/_static/custom.css`).
