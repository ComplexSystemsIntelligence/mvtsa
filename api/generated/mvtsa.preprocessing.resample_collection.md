> Resample every series of a collection to a common length. length may be an int or "mean", "max", "min". Returns a 3-D array (N, length, n).

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.preprocessing.resample_collection.html

# mvtsa.preprocessing.resample_collection

mvtsa.preprocessing.resample_collection(*data*, *length='mean'*, *kind='linear'*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/preprocessing.html#resample_collection)

Resample every series of a collection to a common length.

`length` may be an int or `"mean"`, `"max"`, `"min"`. Returns a 3-D array `(N,length,n)`. (Bankó, 2015, interpolated the AUSLAN and SVC2004 data to their average length before lock-step comparison.)
