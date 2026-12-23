> ABBA symbolic representation of a univariate series. Compression tolerance: a linear piece is extended while the squared error stays below (ell-1),tol^2.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.representation.abba.html

# mvtsa.representation.abba

mvtsa.representation.abba(*x*, *tol=0.1*, *n_symbols=None*, *scale=1.0*, *random_state=0*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/representation/symbolic.html#abba)

ABBA symbolic representation of a univariate series.

Parameters:

**tol**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Compression tolerance: a linear piece is extended while the squared error stays below $(\ell-1)\,\text{tol}^2$.

**n_symbols**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Number of symbols (k-means clusters of the pieces); default: the smallest k for which the clustering error is below the tolerance bound, at most 26.

**scale**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Weight of the length relative to the increment in the clustering.

Returns:

**symbols**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

**pieces**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) (`m`, 2)

(length, increment) of every piece.

**centers**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) (`k`, 2)

Representative (length, increment) of every symbol.
