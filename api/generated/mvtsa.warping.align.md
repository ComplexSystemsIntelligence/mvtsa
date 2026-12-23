> Pairwise alignment of two symbol sequences. Linear gap penalty (subtracted). Needleman–Wunsch or Smith–Waterman. Symbol order of a substitution matrix.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.align.html

# mvtsa.warping.align

mvtsa.warping.align(*a*, *b*, *substitution*, *gap=1.0*, *method='global'*, *alphabet=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/warping/alignment.html#align)

Pairwise alignment of two symbol sequences.

Parameters:

**a, b**`sequences``of``symbols`

**substitution**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) (`k`, `k`) `or`[`callable()`](https://docs.python.org/3/builtins/functions.html#callable)`f(s,t)->score`

**gap**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Linear gap penalty (subtracted).

**method**{“global”, “local”}

Needleman–Wunsch or Smith–Waterman.

**alphabet**[sequence](https://docs.python.org/3/glossary.html#term-sequence), `optional`

Symbol order of a substitution matrix.

Returns:

**score**[`float`](https://docs.python.org/3/builtins/functions.html#float)

**pairs**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of` (`i`, `j`)

Aligned positions; `-1` marks a gap.
