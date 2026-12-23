> Piecewise linear approximation of a (multivariate) series. Line of every segment, x≈ a+s,(t-t_start), and its mean value. Slope angles arctan(s) (radians), the trend feature of SPLA.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.representation.PLA.html

# mvtsa.representation.PLA

classmvtsa.representation.PLA(*segmentation*, *intercepts*, *slopes*, *means*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/representation/piecewise.html#PLA)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Piecewise linear approximation of a (multivariate) series.

Attributes:

**segmentation**`Segmentation`

**intercepts, slopes, means**`arrays` (`c`, `n`)

Line of every segment, $x\approx a+s\,(t-t_{start})$, and its mean value.

propertyangles

Slope angles $\arctan(s)$ (radians), the trend feature of SPLA.
