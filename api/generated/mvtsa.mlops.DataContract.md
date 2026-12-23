> Expected properties of input data. Maximal fraction of constant (frozen sensor) channels. Validate X; returns {"valid": bool, "violations": [...]}.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.mlops.DataContract.html

# mvtsa.mlops.DataContract

classmvtsa.mlops.DataContract(*n_variables=None*, *names=None*, *min_length=2*, *allow_nan=False*, *ranges=<factory>*, *max_constant_fraction=0.0*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/mlops/monitoring.html#DataContract)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Expected properties of input data.

Parameters:

**n_variables**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

**names**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of`[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), `optional`

**min_length**[`int`](https://docs.python.org/3/builtins/functions.html#int)

**allow_nan**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)

**ranges**[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict) name/index -> (`low`, `high`), `optional`

**max_constant_fraction**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Maximal fraction of constant (frozen sensor) channels.

check(*X*, *names=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/mlops/monitoring.html#DataContract.check)

Validate `X`; returns `{"valid":bool,"violations":[...]}`.

classmethodinfer(*X*, *names=None*, *margin=0.25*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/mlops/monitoring.html#DataContract.infer)

Contract inferred from reference data (ranges widened by `margin` of the observed span).
