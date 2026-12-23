> Output sensitivities partial y/partial p by forward finite differences. simulate(params) -> array (T, n_outputs): the model output for a parameter vector (with the measured input profile fixed inside).

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.finite_difference_sensitivities.html

# mvtsa.segmentation.finite_difference_sensitivities

mvtsa.segmentation.finite_difference_sensitivities(*simulate*, *params*, *rel_step=0.001*, *relative=True*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/fisher.html#finite_difference_sensitivities)

Output sensitivities $\partial y/\partial p$ by forward finite differences.

Parameters:

**simulate**[`callable()`](https://docs.python.org/3/builtins/functions.html#callable)

`simulate(params)->array(T,n_outputs)`: the model output for a parameter vector (with the measured input profile fixed inside).

**params**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) (p,)

Nominal parameters $p_0$.

**relative**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)

Return $p_i\,\partial y/\partial p_i$ (scaled sensitivities), which makes parameters of different magnitude comparable.

Returns:

**S**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) (`T`, `n_outputs`, `p`)

## Examples using `mvtsa.segmentation.finite_difference_sensitivities`

!

[Informative segments for parameter estimation (MMA polymerization)](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/03_latent_segmentation/plot_05_fisher_mma.html)

Informative segments for parameter estimation (MMA polymerization)

!

[Grade transitions of a polymerization reactor](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/11_applications/plot_01_polymer_grades.html)

Grade transitions of a polymerization reactor
