> SAX transform with n_segments PAA frames and alphabet_size symbols. Lower bound of the Euclidean distance of the z-normalized series from their SAX index arrays (Lin et al., 2003).

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.representation.SAX.html

# mvtsa.representation.SAX

classmvtsa.representation.SAX(*n_segments=8*, *alphabet_size=4*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/representation/symbolic.html#SAX)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

SAX transform with `n_segments` PAA frames and `alphabet_size` symbols.

Examples

```
>>> s = SAX(4, 3)
>>> s.transform(np.arange(16.0))
['a', 'a', 'c', 'c']

```

mindist(*a*, *b*, *length*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/representation/symbolic.html#SAX.mindist)

Lower bound of the Euclidean distance of the z-normalized series from their SAX index arrays (Lin et al., 2003).

transform(*x*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/representation/symbolic.html#SAX.transform)

Symbol list (univariate) or list of words per variable.
