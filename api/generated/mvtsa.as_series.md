> Return X as a 2-D float array (T, n). Accepts lists, 1-D or 2-D numpy arrays and pandas objects. A 1-D input becomes a single column.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.as_series.html

# mvtsa.as_series

mvtsa.as_series(*X*, ***, *dtype=<class'float'>*, *name='X'*, *allow_nan=False*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/_base.html#as_series)

Return `X` as a 2-D float array `(T,n)`.

Accepts lists, 1-D or 2-D numpy arrays and pandas objects. A 1-D input becomes a single column.

```
>>> as_series([1, 2, 3]).shape
(3, 1)

```
