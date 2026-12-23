> Distance matrix of a collection (or between two collections). pairwise method (e.g. a fitted CBDTW). Parallel workers (joblib) for the rows.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.distances.pairwise_distances.html

# mvtsa.distances.pairwise_distances

mvtsa.distances.pairwise_distances(*X*, *Y=None*, *metric='dtw'*, *n_jobs=None*, ***kwargs*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/distances.html#pairwise_distances)

Distance matrix of a collection (or between two collections).

Parameters:

**X, Y**[`collections`](https://docs.python.org/3/library/collections.html#module-collections)

**metric**`name`, [`callable()`](https://docs.python.org/3/builtins/functions.html#callable)`f(x,y,**kwargs)`, `or``an`[`object`](https://docs.python.org/3/builtins/functions.html#object)`with``a`

`pairwise` method (e.g. a fitted [`CBDTW`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.CBDTW.html#mvtsa.warping.CBDTW)).

**n_jobs**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Parallel workers (joblib) for the rows.

Examples

```
>>> C = [np.sin(np.linspace(0, 3, 30)), np.sin(np.linspace(0.2, 3.2, 35))]
>>> pairwise_distances(C, metric="dtw").shape
(2, 2)

```
