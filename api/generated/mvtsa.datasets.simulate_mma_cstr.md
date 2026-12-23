> Isothermal MMA polymerization CSTR (four states, one input). States: monomer and initiator concentrations C_m, C_I and the zeroth and first moments D_0, D_1 of the dead polymer chains; input: initiator flow rate F_I (m³/h);

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.simulate_mma_cstr.html

# mvtsa.datasets.simulate_mma_cstr

mvtsa.datasets.simulate_mma_cstr(*initiator_flow*, *t_end=None*, *dt=0.05*, *params=None*, *x0=None*, *return_states=False*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/datasets/generators.html#simulate_mma_cstr)

Isothermal MMA polymerization CSTR (four states, one input).

States: monomer and initiator concentrations $C_m, C_I$ and the zeroth and first moments $D_0, D_1$ of the dead polymer chains; input: initiator flow rate $F_I$ (m³/h); output: number-average molecular weight $y=D_1/D_0$ (kg/kmol). The nominal input $F_I=0.016783$ gives $y\approx 25\,000$.

Parameters:

**initiator_flow**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) (T,) `or`[`callable()`](https://docs.python.org/3/builtins/functions.html#callable)

Input profile sampled every `dt` hours (or a function of time).

**params**[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict), `optional`

Overrides of [`MMA_PARAMETERS`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.MMA_PARAMETERS.html#mvtsa.datasets.MMA_PARAMETERS) (e.g. perturbed `kp`, `kI` for sensitivity analysis).

Returns:

**y**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) (T,)

Number-average molecular weight (or `(y,states)`).

## Examples using `mvtsa.datasets.simulate_mma_cstr`

!

[Informative segments for parameter estimation (MMA polymerization)](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/03_latent_segmentation/plot_05_fisher_mma.html)

Informative segments for parameter estimation (MMA polymerization)

!

[Grade transitions of a polymerization reactor](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/11_applications/plot_01_polymer_grades.html)

Grade transitions of a polymerization reactor
