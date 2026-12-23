> Principal component model with monitoring statistics. Retained components (see resolve_n_components()). Subtract the mean before the eigen-decomposition.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.representation.PCAModel.html

# mvtsa.representation.PCAModel

classmvtsa.representation.PCAModel(*n_components=0.95*, *center=True*, *scale=False*, *lags=0*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/representation/pca_models.html#PCAModel)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Principal component model with monitoring statistics.

Parameters:

**n_components**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`float`](https://docs.python.org/3/builtins/functions.html#float) or [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

Retained components (see [`resolve_n_components()`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.representation.resolve_n_components.html#mvtsa.representation.resolve_n_components)).

**center**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)

Subtract the mean before the eigen-decomposition. With `False` the model describes the data about the origin, which makes the $T^2$ statistic sensitive to the drift of the operating point.

**scale**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)

Divide every variable by its standard deviation (correlation PCA).

**lags**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Number of lags: if positive, the model is a dynamic PCA model fitted to the lag-extended matrix ([`mvtsa.preprocessing.dynamize()`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.preprocessing.dynamize.html#mvtsa.preprocessing.dynamize)).

Attributes:

**mean_, scale_**`arrays` (n,)

**eigenvalues_**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) (n,)

All eigenvalues of the covariance matrix, in decreasing order.

**components_**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) (`n`, `p`)

Loadings: the retained eigenvectors as columns.

**n_components_**[`int`](https://docs.python.org/3/builtins/functions.html#int)

**explained_variance_ratio_**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) (p,)

Examples

```
>>> rng = np.random.default_rng(0)
>>> t = rng.normal(size=(200, 1))
>>> X = np.hstack([t, 2 * t, -t]) + 0.01 * rng.normal(size=(200, 3))
>>> PCAModel(0.99).fit(X).n_components_
1

```

contributions(*X*, *statistic='Q'*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/representation/pca_models.html#PCAModel.contributions)

Contribution of every variable to $Q$ or $T^2$ at every sample (columns refer to the possibly lagged variables).

control_limits(*alpha=0.01*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/representation/pca_models.html#PCAModel.control_limits)

Upper control limits of $T^2$ (F distribution) and $Q$ (Jackson and Mudholkar, 1979) at significance `alpha`.

q_statistic(*X*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/representation/pca_models.html#PCAModel.q_statistic)

Squared prediction error $Q(t)=\lVert z_t-UU^{\mathsf T}z_t\rVert^2$.

reconstruct(*X*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/representation/pca_models.html#PCAModel.reconstruct)

Reconstruction in the original units (of the possibly lagged matrix).

similarity(*other*, *kind='krzanowski'*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/representation/pca_models.html#PCAModel.similarity)

PCA similarity factor between two fitted models (see [`krzanowski_similarity()`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.representation.krzanowski_similarity.html#mvtsa.representation.krzanowski_similarity), [`lambda_similarity()`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.representation.lambda_similarity.html#mvtsa.representation.lambda_similarity)).

t2_statistic(*X*, *scaled=True*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/representation/pca_models.html#PCAModel.t2_statistic)

Hotelling $T^2$. With `scaled=False` the unscaled squared norm of the scores is returned (the form used by Bankó, 2015).

transform(*X*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/representation/pca_models.html#PCAModel.transform)

Scores `(T',p)`.

## Examples using `mvtsa.representation.PCAModel`

!

[PCA models: T², Q and similarity factors](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/01_basics/plot_03_pca_models.html)

PCA models: T², Q and similarity factors
