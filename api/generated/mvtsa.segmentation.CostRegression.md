> Model-based cost: residual sum of squares of a linear regression of the targets on the inputs inside the segment.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.CostRegression.html

# mvtsa.segmentation.CostRegression

classmvtsa.segmentation.CostRegression(*targets=(0,)*, *inputs=None*, *intercept=True*, *ridge=1e-08*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/costs.html#CostRegression)

Bases: [`BaseCost`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.BaseCost.html#mvtsa.segmentation.BaseCost)

Model-based cost: residual sum of squares of a linear regression of the `targets` on the `inputs` inside the segment.

Segments become operating ranges in which one linear input–output model is valid: the energy-targeting segmentation of Abonyi, Kulcsár, Balaton and Nagy (2014), where key energy indicators are regressed on the load, and the detection of changes of the linear input–output relationship behind model predictive controllers (Dobos, 2015).

Parameters:

**targets, inputs**`sequences``of``column``indices`

**intercept**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)

**ridge**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Ridge regularization of the normal equations.

n_params()[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/costs.html#CostRegression.n_params)

Number of free parameters of one segment model (for BIC/MDL penalties).

## Examples using `mvtsa.segmentation.CostRegression`

!

[Operating ranges of an energy indicator](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/03_latent_segmentation/plot_06_energy_regression.html)

Operating ranges of an energy indicator
