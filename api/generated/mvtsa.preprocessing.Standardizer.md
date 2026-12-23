> Fit-once, apply-many standardization (for pipelines and deployment). The mean and scale are learned on a reference series or collection and applied unchanged to new data, as required when a segmenter or a drift monitor runs on a…

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.preprocessing.Standardizer.html

# mvtsa.preprocessing.Standardizer

classmvtsa.preprocessing.Standardizer(*method='zscore'*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/preprocessing.html#Standardizer)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Fit-once, apply-many standardization (for pipelines and deployment).

The mean and scale are learned on a reference series or collection and applied unchanged to new data, as required when a segmenter or a drift monitor runs on a stream.

Parameters:

**method**{“zscore”, “minmax”, “robust”, “center”}
