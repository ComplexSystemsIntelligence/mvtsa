> Episode sequence of a univariate signal. Standard deviation of the Gaussian filter (0: no smoothing; default T/60). Larger values remove small features and shorten the episode sequence (Balaskó et al. used 20 for 480 samples).

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.representation.triangular_episodes.html

# mvtsa.representation.triangular_episodes

mvtsa.representation.triangular_episodes(*x*, *sigma=None*, *eps1=None*, *eps2=None*, *min_duration=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/representation/episodes.html#triangular_episodes)

Episode sequence of a univariate signal.

Parameters:

**x**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) (T,) `or` (`T`, 1)

**sigma**[`float`](https://docs.python.org/3/builtins/functions.html#float), `optional`

Standard deviation of the Gaussian filter (0: no smoothing; default `T/60`). Larger values remove small features and shorten the episode sequence (Balaskó et al. used 20 for 480 samples).

**eps1, eps2**[`float`](https://docs.python.org/3/builtins/functions.html#float), `optional`

Dead zones of the first and second derivative (default: 5 % and 10 % of the standard deviation of the respective derivative).

**min_duration**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Episodes shorter than this (default `max(3,T/100)`) are merged into the neighbour with the same direction (or the longer neighbour).

Examples

```
>>> t = np.linspace(0.5, 2 * np.pi - 0.5, 200)
>>> episode_string(triangular_episodes(np.sin(t), sigma=0))
'ABFCD'

```

## Examples using `mvtsa.representation.triangular_episodes`

!

[Representations: PAA, PLA, SAX, episodes](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/01_basics/plot_02_representations.html)

Representations: PAA, PLA, SAX, episodes

!

[Comparing qualitative trends: episode alignment](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/06_correlation_warping/plot_07_episodes.html)

Comparing qualitative trends: episode alignment
