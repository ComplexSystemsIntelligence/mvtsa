> State detection with a Gaussian HMM. Number of hidden states, or select it from 1..``max_states`` by BIC. Pseudo-count added to the self-transitions in every M-step.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.GaussianHMMSegmenter.html

# mvtsa.segmentation.GaussianHMMSegmenter

classmvtsa.segmentation.GaussianHMMSegmenter(*n_states=3*, *covariance='full'*, *sticky=0.0*, *max_iter=100*, *tol=0.0001*, *n_init=2*, *max_states=8*, *standardize=True*, *random_state=0*, *min_duration=1*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/hmm.html#GaussianHMMSegmenter)

Bases: [`BaseSegmenter`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.BaseSegmenter.html#mvtsa.segmentation.BaseSegmenter)

State detection with a Gaussian HMM.

Parameters:

**n_states**[`int`](https://docs.python.org/3/builtins/functions.html#int) or “bic”

Number of hidden states, or select it from 1..``max_states`` by BIC.

**covariance**{“full”, “diag”}

**sticky**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Pseudo-count added to the self-transitions in every M-step.

**max_iter, tol**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`float`](https://docs.python.org/3/builtins/functions.html#float)

**n_init**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Restarts from different k-means initializations (best likelihood kept).

**max_states**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Upper bound for `n_states="bic"`.

**standardize**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

**min_duration**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Runs of a state shorter than this are absorbed by their neighbours after decoding (see [`mvtsa.simplify.smooth_states()`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.simplify.smooth_states.html#mvtsa.simplify.smooth_states)).

Attributes:

**means_, covars_, transmat_, startprob_**`arrays`

**log_likelihood_**[`float`](https://docs.python.org/3/builtins/functions.html#float)

**posteriors_**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) (`T`, `K`)

Smoothed state probabilities.

**states_**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) (T,)

Viterbi state sequence.

predict(*X*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/hmm.html#GaussianHMMSegmenter.predict)

Viterbi states of new data with the fitted model.

## Examples using `mvtsa.segmentation.GaussianHMMSegmenter`

!

[Recurring operating states](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/04_modern_segmentation/plot_02_states.html)

Recurring operating states

!

[Explaining operating regimes](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/11_applications/plot_03_regime_explanation.html)

Explaining operating regimes
